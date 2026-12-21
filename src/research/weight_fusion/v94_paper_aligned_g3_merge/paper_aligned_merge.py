"""V94.0 — 严格按 2026-11/12 论文源码公式实现的 G3-v2 对照实验与静默丢失审计。

精确公式来源（2026-12-21 下载 arXiv e-print 源码逐式核对）：
1. GTA (arXiv:2612.30663, Alg. 1, Thm. 1–2):
     τ_t = U_t Σ_t V_t^T,  Ĥ_t = V_t Σ_t  (d_in × r)
     G_t^(0) = I_{d_in},  Adam(lr=ζ=1e-3, wd=0.0, K=300)
     L_PSI^(t)(G_t) = ‖G_t Ĥ_t - Ĥ_t‖_F^2 + Σ_{i≠t} ‖G_t Ĥ_i‖_F^2
     τ_m^(GTA) = Σ_t τ_t G_t^(K)
   附闭式 ACTMat 极限对照: G_t^* = C_t (S + eps·I)^{-1}, C_t = Ĥ_t Ĥ_t^T, S = Σ_i C_i.

2. CUSD (arXiv:2611.04108, Alg. 1–2, App. B–D):
     G_i = A_i^T A_i + π I_n  (π=1e-3)
     S̃_π = [1/(K(K-1))] Σ_{i<j} (solve(G_j, G_i) + solve(G_i, G_j))
     S_π = 0.5 (S̃_π + S̃_π^T) = V Λ V^T  (descending)
     σ_{ik} = ‖A_i v_k‖_2,  d_k = Std_i(σ̃_{ik})
     Scott KDE (h = std(d) · n^{-1/5}, 1000-pt grid) 找最接近中点的极小值谷 δ
     P_C = V_C V_C^T, P_U = I - P_C, C_i = A_i P_C, R_i = A_i P_U
     τ_m = F(C_1..C_K) + β_cusd · Σ_i R_i   (为避免与 β 墙混淆，变量记为 beta_cusd)

3. HR-Merge (arXiv:2611.27377, Alg. 1, Tab. hyperparams_full):
     Stage-0: Δ_M^0 = M({Δ_t}),  θ^0 = θ_0 + α_0 Δ_M^0
     g_t = max(0, 1 - A_t(θ^0) / A_t(θ_t)),  ε_t = Δ_t - α_0 Δ_M^0
     τ = c · std({g_t})  (TIES: c=0.3, WeightAvg: c=2.4; 若 std≈0 则 w_t=1)
     w_t = T · softmax(g / τ)_t,  Δ_M^1 = M({w_t ε_t})
     α_1^* = argmax_{α_1 ∈ {0} ∪ G} (1/T) Σ_t a_t^{-1} A_t(θ_0 + α_0 Δ_M^0 + α_1 Δ_M^1)

4. Silent Exclusive-Fact Loss & Allocation Law (arXiv:2612.30467, Eq. 1 & §4):
     ΔNLL(x) = NLL_M(x) - NLL_own(x) > t   (t ∈ {0.5, 1.0, 2.0} nats)
     同时对比:
       - Pool A: 无锚定盲区 + 2:1 冗余 (WS0, WS1_dup, BS)   [复现 v91/v93-A]
       - Pool C: KL(1.0)+L2(5e-3)+masked CE 锚定盲区        [复现 v93-C]
       - Pool D: 固定总预算等分曝光 (Allocation Law, K/2 vs K/2 覆盖 {0,1,2,3})
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = Path(__file__).resolve().parent
SRC_ROOT = THIS.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hetero_moe.eval import SplitGuard, paired_bootstrap_ci

CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
BUNDLE_PATH = CACHE_DIR / "v87_bert_l4_ffn_agnews640.pt"
SEEDS = (0, 1, 2, 3, 4)
NUM_CLASSES = 4
WS_CLASSES = (0, 1)
BS_CLASSES = (2, 3)


# ==================== Shared FFN & Base Training ====================

def _ffn_forward(x, w1, b1, w2, b2, ln_w, ln_b):
    h = F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2)
    return F.layer_norm(x + h, (x.shape[-1],), ln_w, ln_b)


def _fit_shared_head(x_tr, y_tr, base_w):
    with torch.no_grad():
        h = _ffn_forward(x_tr, base_w["w1"], base_w["b1"], base_w["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
    torch.manual_seed(42)
    head = nn.Linear(h.shape[-1], NUM_CLASSES)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-2, weight_decay=1e-2)
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(h), y_tr).backward()
        opt.step()
    return head.weight.detach().clone(), head.bias.detach().clone()


def _kl_l2_anchor_loss(
    logits: torch.Tensor,
    base_logits: torch.Tensor,
    targets: torch.Tensor,
    allowed_classes: Sequence[int],
    delta_w1: torch.Tensor,
    delta_w2: torch.Tensor,
    lambda_kl: float = 1.0,
    lambda_l2: float = 5e-3,
) -> torch.Tensor:
    mask = torch.full_like(logits, float("-inf"))
    idx = torch.tensor(list(allowed_classes), dtype=torch.long, device=logits.device)
    mask[:, idx] = 0.0
    ce = F.cross_entropy(logits + mask, targets)
    p_base = F.softmax(base_logits.detach(), dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    kl = F.kl_div(log_p, p_base, reduction="batchmean")
    l2 = delta_w1.pow(2).sum() + delta_w2.pow(2).sum()
    return ce + lambda_kl * kl + lambda_l2 * l2


def _train_delta(
    x_tr, y_tr, sample_idx: torch.Tensor, base_w, hw, hb, allowed_classes,
    anchored: bool = False, lambda_kl: float = 1.0, lambda_l2: float = 5e-3,
    rank: int = 16, steps: int = 150, lr: float = 1e-2, seed: int = 0,
    x_va=None, y_va=None, device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    d_in, d_ff = base_w["w1"].shape[1], base_w["w1"].shape[0]
    d_out = base_w["w2"].shape[0]
    a1 = nn.Parameter(torch.randn(rank, d_in, device=device) * 0.02)
    b1 = nn.Parameter(torch.zeros(d_ff, rank, device=device))
    a2 = nn.Parameter(torch.randn(rank, d_ff, device=device) * 0.02)
    b2 = nn.Parameter(torch.zeros(d_out, rank, device=device))

    xs, ys = x_tr[sample_idx].to(device), y_tr[sample_idx].to(device)
    w1_0, b1_0 = base_w["w1"].to(device), base_w["b1"].to(device)
    w2_0, b2_0 = base_w["w2"].to(device), base_w["b2"].to(device)
    ln_w, ln_b = base_w["ln_w"].to(device), base_w["ln_b"].to(device)
    hw_d, hb_d = hw.to(device), hb.to(device)

    with torch.no_grad():
        base_logits = F.linear(_ffn_forward(xs, w1_0, b1_0, w2_0, b2_0, ln_w, ln_b), hw_d, hb_d)

    opt = torch.optim.AdamW([a1, b1, a2, b2], lr=lr, weight_decay=1e-2)
    best_va, best_d = float("inf"), None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        dw1, dw2 = b1 @ a1, b2 @ a2
        h = _ffn_forward(xs, w1_0 + dw1, b1_0, w2_0 + dw2, b2_0, ln_w, ln_b)
        logits = F.linear(h, hw_d, hb_d)
        if anchored:
            loss = _kl_l2_anchor_loss(logits, base_logits, ys, allowed_classes, dw1, dw2, lambda_kl, lambda_l2)
        else:
            loss = F.cross_entropy(logits, ys)
        loss.backward()
        opt.step()
        if x_va is not None and (step % 10 == 0 or step == steps - 1):
            with torch.no_grad():
                hv = _ffn_forward(x_va.to(device), w1_0 + b1 @ a1, b1_0, w2_0 + b2 @ a2, b2_0, ln_w, ln_b)
                vce = float(F.cross_entropy(F.linear(hv, hw_d, hb_d), y_va.to(device)).item())
                if vce < best_va:
                    best_va = vce
                    best_d = {"w1": (b1 @ a1).detach().cpu().clone(), "w2": (b2 @ a2).detach().cpu().clone()}
    if best_d is not None:
        return best_d
    with torch.no_grad():
        return {"w1": (b1 @ a1).detach().cpu().clone(), "w2": (b2 @ a2).detach().cpu().clone()}


def _eval(x, y, base_w, delta, hw, hb) -> Tuple[float, float, torch.Tensor]:
    with torch.no_grad():
        h = _ffn_forward(x, base_w["w1"] + delta["w1"], base_w["b1"], base_w["w2"] + delta["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
        logits = F.linear(h, hw, hb)
        return float((logits.argmax(-1) == y).float().mean().item()), float(F.cross_entropy(logits, y).item()), logits


def _ties_merge(
    deltas: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
    density: float = 0.5,
    scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    k = len(deltas)
    w = torch.full((k,), 1.0 / k) if weights is None else torch.tensor(list(weights), dtype=torch.float32)
    w = w / w.sum().clamp(min=1e-12)
    merged: Dict[str, torch.Tensor] = {}
    for name in deltas[0].keys():
        flat = torch.stack([d[name].detach().float() for d in deltas], dim=0).reshape(k, -1)
        if density < 1.0:
            n_keep = max(1, int(round(flat.shape[1] * density)))
            trimmed = torch.zeros_like(flat)
            for i in range(k):
                _, idx = flat[i].abs().topk(n_keep)
                trimmed[i, idx] = flat[i, idx]
        else:
            trimmed = flat
        ws = (w.unsqueeze(1) * trimmed).sum(dim=0)
        sign = torch.sign(ws)
        agree = (torch.sign(trimmed) == sign.unsqueeze(0)) & (sign.unsqueeze(0) != 0)
        wa = w.unsqueeze(1) * agree.float()
        den = wa.sum(dim=0)
        out = torch.where(den > 1e-12, (wa * trimmed).sum(dim=0) / den.clamp(min=1e-12), torch.zeros_like(ws))
        merged[name] = (out * scale).reshape(deltas[0][name].shape)
    return merged


# ==================== Paper 1: GTA (arXiv:2612.30663) ====================

def gta_merge_matrices(
    taus: Sequence[torch.Tensor],
    steps: int = 300,
    lr: float = 1e-3,
    task_groups: Optional[Sequence[int]] = None,
    rank_tol: float = 1e-10,
    scale: float = 1.0,
    device: str = "cpu",
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Exact Alg. 1 of GTA (arXiv:2612.30663) for one linear layer matrix family.

    If `task_groups` is provided (e.g., [0, 0, 1] for redundant WS0/WS1_dup + BS),
    each group's surrogate inputs are averaged/merged only against *other* task groups,
    and within-group gated vectors are averaged equally (1/group_size) to prevent 2:1 hijacking.
    """
    n_exp = len(taus)
    d_in = taus[0].shape[1]
    taus_d = [t.detach().float().to(device) for t in taus]

    if task_groups is None:
        # Standard per-expert GTA (exactly Alg. 1 treating each checkpoint as a distinct task)
        h_hats = []
        for t in taus_d:
            u, s, vh = torch.linalg.svd(t, full_matrices=False)
            keep = s > rank_tol * s.max().clamp(min=1e-12)
            h_hats.append((vh[keep].t() * s[keep].unsqueeze(0)).contiguous())  # [d_in, r]
        merged = torch.zeros_like(taus_d[0])
        gates = []
        for idx in range(n_exp):
            g = nn.Parameter(torch.eye(d_in, device=device, dtype=torch.float32))
            opt = torch.optim.Adam([g], lr=lr, weight_decay=0.0)
            h_self = h_hats[idx]
            h_others = [h_hats[j] for j in range(n_exp) if j != idx]
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                loss = (g @ h_self - h_self).pow(2).sum()
                for ho in h_others:
                    loss = loss + (g @ ho).pow(2).sum()
                loss.backward()
                opt.step()
            gd = g.detach()
            gates.append(gd.cpu())
            merged = merged + taus_d[idx] @ gd
        return (merged * scale).cpu(), gates

    # Task-grouped GTA: deduplicate redundant checkpoints sharing the same task group
    unique_groups = sorted(set(task_groups))
    grp_taus: Dict[int, torch.Tensor] = {}
    for gid in unique_groups:
        members = [taus_d[i] for i, g in enumerate(task_groups) if g == gid]
        grp_taus[gid] = torch.stack(members, dim=0).mean(dim=0)
    h_hats_g: Dict[int, torch.Tensor] = {}
    for gid, t in grp_taus.items():
        u, s, vh = torch.linalg.svd(t, full_matrices=False)
        keep = s > rank_tol * s.max().clamp(min=1e-12)
        h_hats_g[gid] = (vh[keep].t() * s[keep].unsqueeze(0)).contiguous()
    merged = torch.zeros_like(taus_d[0])
    gates_g = []
    for gid in unique_groups:
        g = nn.Parameter(torch.eye(d_in, device=device, dtype=torch.float32))
        opt = torch.optim.Adam([g], lr=lr, weight_decay=0.0)
        h_self = h_hats_g[gid]
        h_others = [h_hats_g[og] for og in unique_groups if og != gid]
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = (g @ h_self - h_self).pow(2).sum()
            for ho in h_others:
                loss = loss + (g @ ho).pow(2).sum()
            loss.backward()
            opt.step()
        gd = g.detach()
        gates_g.append(gd.cpu())
        merged = merged + grp_taus[gid] @ gd
    return (merged * scale).cpu(), gates_g


def gta_closed_form_actmat(
    taus: Sequence[torch.Tensor],
    task_groups: Optional[Sequence[int]] = None,
    ridge: float = 1e-6,
    scale: float = 1.0,
) -> torch.Tensor:
    """Closed-form ACTMat limit of GTA (Theorem 2): G_t* = C_t (S + ridge*I)^{-1}."""
    if task_groups is not None:
        unique_groups = sorted(set(task_groups))
        eff = [torch.stack([taus[i].detach().float() for i, g in enumerate(task_groups) if g == gid], dim=0).mean(0)
               for gid in unique_groups]
    else:
        eff = [t.detach().float() for t in taus]
    d_in = eff[0].shape[1]
    covs = [t.t() @ t for t in eff]  # since H_t H_t^T = V Σ^2 V^T = τ^T τ
    s_mat = sum(covs) + ridge * torch.eye(d_in, dtype=torch.float32)
    # Solve (S)^T G_t^T = C_t^T -> G_t = C_t S^{-1}; note τ_t G_t = τ_t C_t S^{-1}
    merged = torch.zeros_like(eff[0])
    for t, c in zip(eff, covs):
        g_t = torch.linalg.solve(s_mat, c.t()).t()
        merged = merged + t @ g_t
    return merged * scale


# ==================== Paper 2: CUSD (arXiv:2611.04108) ====================

def _scott_kde_valley(scores: np.ndarray, grid_n: int = 1000) -> Optional[float]:
    s_min, s_max = float(scores.min()), float(scores.max())
    if s_max - s_min < 1e-12 or len(scores) < 4:
        return None
    std = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
    if std < 1e-12:
        return None
    h = std * (len(scores) ** (-0.2))
    grid = np.linspace(s_min, s_max, grid_n)
    # Vectorized Gaussian KDE in chunks to keep memory tiny
    diff = (grid[:, None] - scores[None, :]) / h
    dens = np.exp(-0.5 * diff * diff).mean(axis=1) / (h * math.sqrt(2.0 * math.pi))
    valleys = [grid[i] for i in range(1, grid_n - 1) if dens[i] < dens[i - 1] and dens[i] <= dens[i + 1]]
    if not valleys:
        return None
    mid = 0.5 * (s_min + s_max)
    return float(min(valleys, key=lambda v: abs(v - mid)))


def cusd_decompose_matrices(
    mats: Sequence[torch.Tensor],
    pi: float = 1e-3,
    scoring: str = "absolute",
) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, float]]:
    """Exact Alg. 2 (HO-GSVD shared basis) + App. C (Scott KDE) + Prop. 2 (orthogonal P_C, P_U)."""
    k = len(mats)
    n = mats[0].shape[1]
    a64 = [m.detach().to(torch.float64) for m in mats]
    eye = torch.eye(n, dtype=torch.float64)
    grams = [a.t() @ a + pi * eye for a in a64]

    s_tilde = torch.zeros((n, n), dtype=torch.float64)
    for i in range(k):
        for j in range(i + 1, k):
            s_tilde = s_tilde + torch.linalg.solve(grams[j], grams[i]) + torch.linalg.solve(grams[i], grams[j])
    s_tilde = s_tilde / (k * (k - 1))
    s_sym = 0.5 * (s_tilde + s_tilde.t())
    eigvals, eigvecs = torch.linalg.eigh(s_sym)
    order = torch.argsort(eigvals, descending=True)
    v = eigvecs[:, order]  # [n, n]

    # Directional energies σ_{ik} = ‖A_i v_k‖_2
    sig = torch.stack([torch.linalg.norm(a @ v, dim=0) for a in a64], dim=0)  # [K, n]
    if scoring == "relative":
        denom = sig.mean(dim=0, keepdim=True).clamp(min=1e-12)
        sig_tilde = sig / denom
    else:
        sig_tilde = sig
    d = sig_tilde.std(dim=0, unbiased=True).cpu().numpy()

    delta = _scott_kde_valley(d)
    if delta is None:
        c_mask = torch.ones(n, dtype=torch.bool)
    else:
        c_mask = torch.from_numpy(d < delta)
    u_mask = ~c_mask

    v_c = v[:, c_mask]
    p_c = v_c @ v_c.t() if v_c.shape[1] > 0 else torch.zeros((n, n), dtype=torch.float64)
    p_u = eye - p_c
    commons = [(a @ p_c).to(torch.float32) for a in a64]
    uniques = [(a @ p_u).to(torch.float32) for a in a64]
    meta = {
        "n_common": int(c_mask.sum().item()),
        "n_unique": int(u_mask.sum().item()),
        "frac_unique": float(u_mask.float().mean().item()),
        "delta": -1.0 if delta is None else float(delta),
    }
    return commons, uniques, meta


def cusd_decompose_and_merge(
    deltas: Sequence[Dict[str, torch.Tensor]],
    base_op: Callable[[Sequence[Dict[str, torch.Tensor]]], Dict[str, torch.Tensor]],
    beta_cusd: float = 0.5,
    pi: float = 1e-3,
    scoring: str = "absolute",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, float]]]:
    """Apply CUSD per parameter matrix and combine F(C_1..C_K) + beta_cusd * Σ_i R_i."""
    k = len(deltas)
    c_deltas: List[Dict[str, torch.Tensor]] = [{} for _ in range(k)]
    r_sums: Dict[str, torch.Tensor] = {}
    metas: Dict[str, Dict[str, float]] = {}
    for name in deltas[0].keys():
        cs, us, meta = cusd_decompose_matrices([d[name] for d in deltas], pi=pi, scoring=scoring)
        for i in range(k):
            c_deltas[i][name] = cs[i]
        r_sums[name] = torch.stack(us, dim=0).sum(dim=0)
        metas[name] = meta
    merged_c = base_op(c_deltas)
    out = {name: merged_c[name] + beta_cusd * r_sums[name] for name in deltas[0].keys()}
    return out, metas


# ==================== Paper 3: HR-Merge (arXiv:2611.27377) ====================

def hr_merge_wrap(
    deltas: Sequence[Dict[str, torch.Tensor]],
    base_op: Callable[[Sequence[Dict[str, torch.Tensor]]], Dict[str, torch.Tensor]],
    eval_task_acc: Callable[[Dict[str, torch.Tensor], int], float],
    expert_val_accs: Sequence[float],
    alpha0_grid: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    alpha1_grid: Sequence[float] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0),
    c_temp: float = 0.3,
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Exact Alg. 1 of HR-Merge (arXiv:2611.27377) with fail-closed α1=0 fallback."""
    t_cnt = len(deltas)
    d_m0 = base_op(deltas)
    # Pick α0 on normalized mean val acc across tasks
    best_a0, best_s0 = alpha0_grid[0], -1.0
    for a0 in alpha0_grid:
        cand = {n: d_m0[n] * a0 for n in d_m0}
        score = float(np.mean([eval_task_acc(cand, t) / max(expert_val_accs[t], 1e-6) for t in range(t_cnt)]))
        if score > best_s0:
            best_s0, best_a0 = score, a0

    base_merged = {n: d_m0[n] * best_a0 for n in d_m0}
    headrooms = [
        max(0.0, 1.0 - eval_task_acc(base_merged, t) / max(expert_val_accs[t], 1e-6))
        for t in range(t_cnt)
    ]
    g_arr = np.array(headrooms, dtype=np.float64)
    g_std = float(g_arr.std())
    if g_std < 1e-8:
        weights = np.ones(t_cnt, dtype=np.float64)
    else:
        tau = max(c_temp * g_std, 1e-8)
        z = (g_arr - g_arr.max()) / tau
        sm = np.exp(z) / np.exp(z).sum()
        weights = t_cnt * sm

    residuals = [
        {n: (deltas[t][n] - base_merged[n]) * float(weights[t]) for n in d_m0}
        for t in range(t_cnt)
    ]
    d_m1 = base_op(residuals)

    # Select α1* ∈ {0} ∪ alpha1_grid (fail-closed)
    best_a1, best_s1 = 0.0, best_s0
    for a1 in alpha1_grid:
        cand = {n: base_merged[n] + d_m1[n] * a1 for n in d_m0}
        score = float(np.mean([eval_task_acc(cand, t) / max(expert_val_accs[t], 1e-6) for t in range(t_cnt)]))
        if score > best_s1 + 1e-12:
            best_s1, best_a1 = score, a1

    final_d = {n: base_merged[n] + d_m1[n] * best_a1 for n in d_m0}
    info = {
        "alpha0": float(best_a0),
        "alpha1": float(best_a1),
        "headrooms": [round(float(x), 4) for x in headrooms],
        "weights": [round(float(x), 4) for x in weights.tolist()],
        "val_norm_stage0": float(best_s0),
        "val_norm_stage1": float(best_s1),
        "fell_back_to_stage0": bool(best_a1 == 0.0),
    }
    return final_d, info


# ==================== Paper 4: Silent Exclusive-Fact Audit (arXiv:2612.30467) ====================

def exclusive_retention_audit(
    merged_logits: torch.Tensor,
    parent_logits_ws: torch.Tensor,
    parent_logits_bs: torch.Tensor,
    base_logits: torch.Tensor,
    y_true: torch.Tensor,
    thresholds: Sequence[float] = (0.5, 1.0, 2.0),
) -> Dict:
    """Per-subset accuracy, exclusive retention, and per-item ΔNLL = NLL_M - NLL_own (Eq. 1)."""
    ws_mask = (y_true == 0) | (y_true == 1)
    bs_mask = (y_true == 2) | (y_true == 3)
    nll_m = F.cross_entropy(merged_logits, y_true, reduction="none")
    nll_b = F.cross_entropy(base_logits, y_true, reduction="none")
    nll_ws = F.cross_entropy(parent_logits_ws, y_true, reduction="none")
    nll_bs = F.cross_entropy(parent_logits_bs, y_true, reduction="none")

    pred_m = merged_logits.argmax(-1)
    pred_ws = parent_logits_ws.argmax(-1)
    pred_bs = parent_logits_bs.argmax(-1)

    acc_ws = float((pred_m[ws_mask] == y_true[ws_mask]).float().mean().item())
    acc_bs = float((pred_m[bs_mask] == y_true[bs_mask]).float().mean().item())
    p_acc_ws = float((pred_ws[ws_mask] == y_true[ws_mask]).float().mean().item())
    p_acc_bs = float((pred_bs[bs_mask] == y_true[bs_mask]).float().mean().item())

    # Conditional survival on items the storing parent got right (2612.30467 Eq./Fig.2 convention)
    surv_ws = (pred_ws == y_true) & ws_mask
    surv_bs = (pred_bs == y_true) & bs_mask
    ret_ws = float((pred_m[surv_ws] == y_true[surv_ws]).float().mean().item()) if surv_ws.any() else 0.0
    ret_bs = float((pred_m[surv_bs] == y_true[surv_bs]).float().mean().item()) if surv_bs.any() else 0.0

    dnll_ws = nll_m[surv_ws] - nll_ws[surv_ws]
    dnll_bs = nll_m[surv_bs] - nll_bs[surv_bs]
    dnll_all = torch.cat([dnll_ws, dnll_bs], dim=0)
    dnll_base_ws = nll_b[surv_ws] - nll_ws[surv_ws]
    dnll_base_bs = nll_b[surv_bs] - nll_bs[surv_bs]

    # Exclusive-loss fraction: items the parent knew (correct) that merged model fails
    lost_all = torch.cat([(pred_m[surv_ws] != y_true[surv_ws]), (pred_m[surv_bs] != y_true[surv_bs])], dim=0)

    out = {
        "acc_ws": acc_ws,
        "acc_bs": acc_bs,
        "worst_subset_acc": min(acc_ws, acc_bs),
        "parent_acc_ws": p_acc_ws,
        "parent_acc_bs": p_acc_bs,
        "cond_retention_ws": ret_ws,
        "cond_retention_bs": ret_bs,
        "cond_retention_mean": 0.5 * (ret_ws + ret_bs),
        "lost_frac": float(lost_all.float().mean().item()),
        "mean_dnll_ws": float(dnll_ws.mean().item()) if dnll_ws.numel() else 0.0,
        "mean_dnll_bs": float(dnll_bs.mean().item()) if dnll_bs.numel() else 0.0,
        "mean_dnll_all": float(dnll_all.mean().item()) if dnll_all.numel() else 0.0,
        "base_mean_dnll_ws": float(dnll_base_ws.mean().item()) if dnll_base_ws.numel() else 0.0,
        "base_mean_dnll_bs": float(dnll_base_bs.mean().item()) if dnll_base_bs.numel() else 0.0,
    }
    for t in thresholds:
        key = f"frac_dnll_gt_{str(t).replace('.', 'p')}"
        out[key] = float((dnll_all > t).float().mean().item()) if dnll_all.numel() else 0.0
    return out


# ==================== Pool Runner ====================

def _eval_pool_methods(
    deltas: List[Dict[str, torch.Tensor]],
    task_groups: List[int],
    subset_masks_va: List[torch.Tensor],
    x_va, y_va, x_te, y_te, base_w, hw, hb, base_log_te, device: str, seed: int,
) -> Dict:
    base_acc, base_ce, _ = _eval(x_te, y_te, base_w, {"w1": torch.zeros_like(base_w["w1"]), "w2": torch.zeros_like(base_w["w2"])}, hw, hb)
    exp_va_accs = []
    exp_te_logs = []
    for i, d in enumerate(deltas):
        va_a, _, _ = _eval(x_va[subset_masks_va[i]], y_va[subset_masks_va[i]], base_w, d, hw, hb)
        exp_va_accs.append(va_a)
        _, _, tl = _eval(x_te, y_te, base_w, d, hw, hb)
        exp_te_logs.append(tl)

    # Full-val best single (honest selection)
    full_va_accs = [_eval(x_va, y_va, base_w, d, hw, hb)[0] for d in deltas]
    bs_idx = int(np.argmax(full_va_accs))

    # Baselines
    naive_d = {n: torch.stack([d[n] for d in deltas], dim=0).mean(0) for n in deltas[0]}
    g = torch.Generator().manual_seed(seed + 999)
    rw = torch.rand(len(deltas), generator=g); rw = rw / rw.sum()
    rand_d = {
        n: sum(rw[i] * deltas[i][n] * torch.where(torch.rand(deltas[i][n].shape, generator=g) < 0.5, -1.0, 1.0)
               for i in range(len(deltas)))
        for n in deltas[0]
    }

    # Select standard TIES (uniform) on val
    best_ties_ce, ties_d, ties_cfg = float("inf"), None, (0.5, 0.5)
    for dens in (0.3, 0.5, 0.8, 1.0):
        rd = _ties_merge(deltas, density=dens, scale=1.0)
        for sc in (0.05, 0.15, 0.3, 0.5, 0.75, 1.0, 1.25):
            cd = {n: v * sc for n, v in rd.items()}
            _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
            if vce < best_ties_ce:
                best_ties_ce, ties_d, ties_cfg = vce, cd, (dens, sc)

    # Method 1a: GTA per-expert (exact Alg. 1 treating 3 experts separately)
    gta_raw_d = {}
    for n in deltas[0]:
        m, _ = gta_merge_matrices([d[n] for d in deltas], steps=300, lr=1e-3, task_groups=None, scale=1.0, device=device)
        gta_raw_d[n] = m
    best_g_ce, gta_pe_d, gta_pe_sc = float("inf"), gta_raw_d, 1.0
    for sc in (0.05, 0.15, 0.3, 0.5, 0.75, 1.0):
        cd = {n: v * sc for n, v in gta_raw_d.items()}
        _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
        if vce < best_g_ce:
            best_g_ce, gta_pe_d, gta_pe_sc = vce, cd, sc

    # Method 1b: GTA task-grouped (exact Alg. 1 deduplicating duplicate WS0/WS1_dup cluster)
    gta_grp_raw = {}
    for n in deltas[0]:
        m, _ = gta_merge_matrices([d[n] for d in deltas], steps=300, lr=1e-3, task_groups=task_groups, scale=1.0, device=device)
        gta_grp_raw[n] = m
    best_gg_ce, gta_grp_d, gta_grp_sc = float("inf"), gta_grp_raw, 1.0
    for sc in (0.05, 0.15, 0.3, 0.5, 0.75, 1.0):
        cd = {n: v * sc for n, v in gta_grp_raw.items()}
        _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
        if vce < best_gg_ce:
            best_gg_ce, gta_grp_d, gta_grp_sc = vce, cd, sc

    # Method 1c: ACTMat closed-form limit (Thm. 2)
    act_raw = {n: gta_closed_form_actmat([d[n] for d in deltas], task_groups=task_groups, ridge=1e-4, scale=1.0) for n in deltas[0]}
    best_ac_ce, act_d, act_sc = float("inf"), act_raw, 1.0
    for sc in (0.05, 0.15, 0.3, 0.5, 0.75, 1.0):
        cd = {n: v * sc for n, v in act_raw.items()}
        _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
        if vce < best_ac_ce:
            best_ac_ce, act_d, act_sc = vce, cd, sc

    # Method 2: CUSD (HO-GSVD + Scott KDE) with TIES and with Mean (beta_cusd selected on val)
    ties_op = lambda ds: _ties_merge(ds, density=ties_cfg[0], scale=1.0)
    mean_op = lambda ds: {n: torch.stack([d[n] for d in ds], dim=0).mean(0) for n in ds[0]}
    c_ties_d0, cusd_meta = cusd_decompose_and_merge(deltas, ties_op, beta_cusd=0.0, pi=1e-3, scoring="absolute")
    c_mean_d0, _ = cusd_decompose_and_merge(deltas, mean_op, beta_cusd=0.0, pi=1e-3, scoring="absolute")
    # Reuse decomposition via difference trick: at beta=0, merged_c = c_d0; unique sum = (beta=1) - (beta=0)
    c_ties_d1, _ = cusd_decompose_and_merge(deltas, ties_op, beta_cusd=1.0, pi=1e-3, scoring="absolute")
    r_sum = {n: c_ties_d1[n] - c_ties_d0[n] for n in deltas[0]}

    def _pick_cusd(mc, tag_sc_grid=(0.05, 0.15, 0.3, 0.5, 0.75, 1.0), betas=(0.0, 0.25, 0.5, 1.0)):
        best_ce, best_d, best_cfg = float("inf"), mc, (0.0, 1.0)
        for bt in betas:
            for sc in tag_sc_grid:
                cd = {n: (mc[n] + bt * r_sum[n]) * sc for n in mc}
                _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
                if vce < best_ce:
                    best_ce, best_d, best_cfg = vce, cd, (bt, sc)
        return best_d, best_cfg

    cusd_ties_d, cusd_ties_cfg = _pick_cusd(c_ties_d0)
    cusd_mean_d, cusd_mean_cfg = _pick_cusd(c_mean_d0)

    # Method 3: HR-Merge wrapper around TIES (c=0.3 exact published!) and WeightAvg (c=2.4 exact!)
    def _eval_t(cand_d, t_idx):
        a, _, _ = _eval(x_va[subset_masks_va[t_idx]], y_va[subset_masks_va[t_idx]], base_w, cand_d, hw, hb)
        return a

    hr_ties_d, hr_ties_info = hr_merge_wrap(
        deltas, lambda ds: _ties_merge(ds, density=ties_cfg[0], scale=1.0),
        _eval_t, exp_va_accs, alpha0_grid=(0.05, 0.15, 0.3, 0.5, 0.75, 1.0),
        alpha1_grid=(0.05, 0.1, 0.2, 0.3, 0.5), c_temp=0.3,
    )
    hr_naive_d, hr_naive_info = hr_merge_wrap(
        deltas, mean_op, _eval_t, exp_va_accs,
        alpha0_grid=(0.05, 0.15, 0.3, 0.5, 0.75, 1.0),
        alpha1_grid=(0.05, 0.1, 0.2, 0.3, 0.5), c_temp=2.4,
    )

    methods = {
        "best_single_val": deltas[bs_idx],
        "naive_weight_avg": naive_d,
        "ties_uniform": ties_d,
        "random_sign_merge": rand_d,
        "gta_per_expert": gta_pe_d,
        "gta_task_grouped": gta_grp_d,
        "gta_actmat_closed": act_d,
        "cusd_ties": cusd_ties_d,
        "cusd_mean": cusd_mean_d,
        "hr_ties": hr_ties_d,
        "hr_naive": hr_naive_d,
    }

    # Storing parent logits for Silent Exclusive-Fact Audit (use WS0 = deltas[0], BS = deltas[-1])
    p_ws_log = exp_te_logs[0]
    p_bs_log = exp_te_logs[-1]
    out_arms = {}
    for name, d in methods.items():
        acc, ce, lg = _eval(x_te, y_te, base_w, d, hw, hb)
        corr = (lg.argmax(-1) == y_te).float().numpy()
        ce_v = F.cross_entropy(lg, y_te, reduction="none").numpy()
        audit = exclusive_retention_audit(lg, p_ws_log, p_bs_log, base_log_te, y_te)
        out_arms[name] = {
            "acc": acc,
            "ce": ce,
            "dw_fro": float(torch.sqrt(d["w1"].pow(2).sum() + d["w2"].pow(2).sum()).item()),
            "audit": audit,
            "_corr": corr,
            "_ce": ce_v,
        }

    base_corr = (base_log_te.argmax(-1) == y_te).float().numpy()
    base_ce_v = F.cross_entropy(base_log_te, y_te, reduction="none").numpy()
    comparisons = {}
    for name in ("gta_per_expert", "gta_task_grouped", "gta_actmat_closed", "cusd_ties", "cusd_mean", "hr_ties", "hr_naive", "ties_uniform", "naive_weight_avg"):
        m = out_arms[name]
        comparisons[name] = {
            "vs_base_acc": paired_bootstrap_ci(m["_corr"], base_corr, n_boot=2000, seed=100 + seed),
            "vs_base_ce": paired_bootstrap_ci(m["_ce"], base_ce_v, n_boot=2000, seed=200 + seed, higher_is_better=False),
            "vs_best_single_acc": paired_bootstrap_ci(m["_corr"], out_arms["best_single_val"]["_corr"], n_boot=2000, seed=300 + seed),
            "vs_naive_acc": paired_bootstrap_ci(m["_corr"], out_arms["naive_weight_avg"]["_corr"], n_boot=2000, seed=400 + seed),
            "vs_random_acc": paired_bootstrap_ci(m["_corr"], out_arms["random_sign_merge"]["_corr"], n_boot=2000, seed=500 + seed),
            "vs_ties_uniform_acc": paired_bootstrap_ci(m["_corr"], out_arms["ties_uniform"]["_corr"], n_boot=2000, seed=600 + seed),
        }

    for v in out_arms.values():
        v.pop("_corr")
        v.pop("_ce")

    return {
        "base_frozen": {"acc": base_acc, "ce": base_ce},
        "meta": {
            "ties_cfg": {"density": ties_cfg[0], "scale": ties_cfg[1]},
            "gta_pe_scale": gta_pe_sc,
            "gta_grp_scale": gta_grp_sc,
            "actmat_scale": act_sc,
            "cusd_w1_frac_unique": cusd_meta["w1"]["frac_unique"],
            "cusd_w2_frac_unique": cusd_meta["w2"]["frac_unique"],
            "cusd_ties_cfg": {"beta_cusd": cusd_ties_cfg[0], "scale": cusd_ties_cfg[1]},
            "cusd_mean_cfg": {"beta_cusd": cusd_mean_cfg[0], "scale": cusd_mean_cfg[1]},
            "hr_ties": hr_ties_info,
            "hr_naive": hr_naive_info,
        },
        "arms": out_arms,
        "comparisons": comparisons,
    }


def run_seed(bundle: Dict[str, torch.Tensor], seed: int, device: str) -> Dict:
    x, y = bundle["pre_ffn"], bundle["labels"]
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(int(x.shape[0]), 0.50, 0.20, seed=42)
    base_w = {k: bundle[k] for k in ("w1", "b1", "w2", "b2", "ln_w", "ln_b")}
    hw, hb = _fit_shared_head(x[tr_idx], y[tr_idx], base_w)
    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_va, y_va = x[va_idx], y[va_idx]
    x_te, y_te = x[te_idx], y[te_idx]

    zero_d = {"w1": torch.zeros_like(base_w["w1"]), "w2": torch.zeros_like(base_w["w2"])}
    _, _, base_log_te = _eval(x_te, y_te, base_w, zero_d, hw, hb)

    idx_ws = torch.where((y_tr == 0) | (y_tr == 1))[0]
    idx_bs = torch.where((y_tr == 2) | (y_tr == 3))[0]
    m_ws_va = (y_va == 0) | (y_va == 1)
    m_bs_va = (y_va == 2) | (y_va == 3)

    # Pool A: Unanchored disjoint + 2:1 redundancy (repro v91/v93-A)
    dA = [
        _train_delta(x_tr, y_tr, idx_ws, base_w, hw, hb, WS_CLASSES, anchored=False, seed=seed * 100 + 1, device=device),
        _train_delta(x_tr, y_tr, idx_ws, base_w, hw, hb, WS_CLASSES, anchored=False, seed=seed * 100 + 2, device=device),
        _train_delta(x_tr, y_tr, idx_bs, base_w, hw, hb, BS_CLASSES, anchored=False, seed=seed * 100 + 3, device=device),
    ]
    resA = _eval_pool_methods(dA, [0, 0, 1], [m_ws_va, m_ws_va, m_bs_va], x_va, y_va, x_te, y_te, base_w, hw, hb, base_log_te, device, seed)

    # Pool C: KL(1.0)+L2(5e-3)+masked CE anchored disjoint + 2:1 redundancy (repro v93-C)
    dC = [
        _train_delta(x_tr, y_tr, idx_ws, base_w, hw, hb, WS_CLASSES, anchored=True, seed=seed * 100 + 1, device=device),
        _train_delta(x_tr, y_tr, idx_ws, base_w, hw, hb, WS_CLASSES, anchored=True, seed=seed * 100 + 2, device=device),
        _train_delta(x_tr, y_tr, idx_bs, base_w, hw, hb, BS_CLASSES, anchored=True, seed=seed * 100 + 3, device=device),
    ]
    resC = _eval_pool_methods(dC, [0, 0, 1], [m_ws_va, m_ws_va, m_bs_va], x_va, y_va, x_te, y_te, base_w, hw, hb, base_log_te, device, seed)

    # Pool D: Allocation Law (2612.30467) — SAME total exposure budget split 50/50 across 2 branches!
    gen = torch.Generator().manual_seed(seed * 100 + 55)
    perm_ws = idx_ws[torch.randperm(len(idx_ws), generator=gen)]
    perm_bs = idx_bs[torch.randperm(len(idx_bs), generator=gen)]
    half_ws, half_bs = len(perm_ws) // 2, len(perm_bs) // 2
    idx_b0 = torch.cat([perm_ws[:half_ws], perm_bs[:half_bs]])
    idx_b1 = torch.cat([perm_ws[half_ws:], perm_bs[half_bs:]])
    all_va = torch.ones_like(y_va, dtype=torch.bool)
    dD = [
        _train_delta(x_tr, y_tr, idx_b0, base_w, hw, hb, (0, 1, 2, 3), anchored=False, seed=seed * 100 + 11, device=device),
        _train_delta(x_tr, y_tr, idx_b1, base_w, hw, hb, (0, 1, 2, 3), anchored=False, seed=seed * 100 + 12, device=device),
    ]
    resD = _eval_pool_methods(dD, [0, 1], [all_va, all_va], x_va, y_va, x_te, y_te, base_w, hw, hb, base_log_te, device, seed)

    return {"seed": seed, "A_unanchored_disjoint": resA, "C_kl_anchored_disjoint": resC, "D_allocation_law_balanced": resD}


def _summarize_pool(runs: List[Dict], pool_key: str) -> Dict:
    arms = list(runs[0][pool_key]["arms"].keys())
    summary = {}
    for arm in arms:
        accs = [r[pool_key]["arms"][arm]["acc"] for r in runs]
        ces = [r[pool_key]["arms"][arm]["ce"] for r in runs]
        w_accs = [r[pool_key]["arms"][arm]["audit"]["worst_subset_acc"] for r in runs]
        ret_ws = [r[pool_key]["arms"][arm]["audit"]["cond_retention_ws"] for r in runs]
        ret_bs = [r[pool_key]["arms"][arm]["audit"]["cond_retention_bs"] for r in runs]
        ret_m = [r[pool_key]["arms"][arm]["audit"]["cond_retention_mean"] for r in runs]
        dnll = [r[pool_key]["arms"][arm]["audit"]["mean_dnll_all"] for r in runs]
        f2 = [r[pool_key]["arms"][arm]["audit"]["frac_dnll_gt_2p0"] for r in runs]
        entry = {
            "acc_median": statistics.median(accs),
            "ce_median": statistics.median(ces),
            "worst_subset_acc_median": statistics.median(w_accs),
            "cond_ret_ws_median": statistics.median(ret_ws),
            "cond_ret_bs_median": statistics.median(ret_bs),
            "cond_ret_mean_median": statistics.median(ret_m),
            "mean_dnll_median": statistics.median(dnll),
            "frac_dnll_gt_2_median": statistics.median(f2),
            "dw_fro_mean": statistics.mean([r[pool_key]["arms"][arm]["dw_fro"] for r in runs]),
        }
        if arm in runs[0][pool_key]["comparisons"]:
            for cmp_k in ("vs_base_acc", "vs_base_ce", "vs_best_single_acc", "vs_naive_acc", "vs_random_acc", "vs_ties_uniform_acc"):
                entry[f"wins_{cmp_k}"] = sum(1 for r in runs if r[pool_key]["comparisons"][arm][cmp_k]["ci_low"] > 0)
        summary[arm] = entry
    return summary


def main() -> None:
    print("=" * 84)
    print("V94.0 — GTA (2612.30663) / CUSD (2611.04108) / HR-Merge (2611.27377) + 留存审计 (2612.30467)")
    print("=" * 84)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    runs = [run_seed(bundle, s, device) for s in SEEDS]

    base_acc_m = statistics.median([r["A_unanchored_disjoint"]["base_frozen"]["acc"] for r in runs])
    base_ce_m = statistics.median([r["A_unanchored_disjoint"]["base_frozen"]["ce"] for r in runs])
    print(f"base_frozen: acc={base_acc_m:.4f}, CE={base_ce_m:.4f}\n")

    summary = {}
    for pk in ("A_unanchored_disjoint", "C_kl_anchored_disjoint", "D_allocation_law_balanced"):
        sp = _summarize_pool(runs, pk)
        summary[pk] = sp
        print(f"--- [{pk}] ---")
        print(f"{'arm':20s} | {'Acc':>6s} {'CE':>7s} | {'minSub':>6s} {'retWS':>6s} {'retBS':>6s} {'dNLL':>6s} {'f>2':>5s} | wins(bA/bC/bs/nv/rn/tu)")
        for arm, v in sp.items():
            w_str = ""
            if "wins_vs_base_acc" in v:
                w_str = f"{v['wins_vs_base_acc']}/{v['wins_vs_base_ce']}/{v['wins_vs_best_single_acc']}/{v['wins_vs_naive_acc']}/{v['wins_vs_random_acc']}/{v['wins_vs_ties_uniform_acc']}"
            print(
                f"{arm:20s} | {v['acc_median']:6.4f} {v['ce_median']:7.4f} | "
                f"{v['worst_subset_acc_median']:6.4f} {v['cond_ret_ws_median']:6.4f} {v['cond_ret_bs_median']:6.4f} "
                f"{v['mean_dnll_median']:6.3f} {v['frac_dnll_gt_2_median']:5.3f} | {w_str}"
            )
        print()

    # Pre-registered verdict logic (strictly unchanged)
    paper_arms = ("gta_per_expert", "gta_task_grouped", "gta_actmat_closed", "cusd_ties", "cusd_mean", "hr_ties", "hr_naive")
    full_pass_winners = []
    partial_winners = []
    for pk in ("A_unanchored_disjoint", "C_kl_anchored_disjoint"):
        for arm in paper_arms:
            v = summary[pk][arm]
            if (
                v["acc_median"] > base_acc_m
                and v["wins_vs_base_acc"] >= 3
                and v["wins_vs_best_single_acc"] >= 3
                and v["wins_vs_naive_acc"] >= 3
                and v["wins_vs_random_acc"] >= 3
                and v["frac_dnll_gt_2_median"] < 0.20
            ):
                full_pass_winners.append(f"{pk}:{arm}")
            if v["wins_vs_ties_uniform_acc"] >= 3 or v["wins_vs_best_single_acc"] >= 3:
                partial_winners.append(f"{pk}:{arm}")

    ret_a_naive = summary["A_unanchored_disjoint"]["naive_weight_avg"]["cond_ret_mean_median"]
    ret_d_naive = summary["D_allocation_law_balanced"]["naive_weight_avg"]["cond_ret_mean_median"]
    alloc_gap_closed = (ret_d_naive - ret_a_naive) / max(1.0 - ret_a_naive, 1e-6)
    alloc_verified = alloc_gap_closed >= 0.50

    if full_pass_winners:
        verdict = "G3_V94_PASS"
    elif partial_winners or alloc_verified:
        verdict = "G3_V94_PARTIAL_GAIN"
    else:
        verdict = "G3_V94_FAIL"

    print(f"Allocation Law (naive ret A→D): {ret_a_naive:.4f} → {ret_d_naive:.4f} (gap_closed={alloc_gap_closed:.3f})")
    print(f"裁决: {verdict} | full_pass={full_pass_winners} | partial={partial_winners} | alloc_verified={alloc_verified}")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "94.0",
        "slug": "v94_paper_aligned_g3_merge",
        "script_sha256": sha,
        "verdict": verdict,
        "base_frozen": {"acc_median": base_acc_m, "ce_median": base_ce_m},
        "allocation_law": {
            "pool_a_naive_cond_ret_mean": ret_a_naive,
            "pool_d_naive_cond_ret_mean": ret_d_naive,
            "gap_closed_ratio": alloc_gap_closed,
            "verified_ge_0p5": alloc_verified,
        },
        "criteria": {
            "full_pass_winners": full_pass_winners,
            "partial_winners": partial_winners,
            "alloc_verified": alloc_verified,
        },
        "summary": summary,
        "runs": runs,
    }
    res_dir = THIS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"写入: {dst}")


if __name__ == "__main__":
    main()
