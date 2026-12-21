"""V93.0 — G3-v2 消融：KL 底座锚定 + L2 增量正则 + 小步长 scale ∈ [0.05..1.5]。

直接针对 v91.0 (G3_DISJOINT_FAIL) 定位的核心死穴——“无锚定盲区专家的反类抑制偏置碰撞”:
  - v91 中 E0/E1 (仅见 {0,1}) 与 E2 (仅见 {2,3}) 无约束训练 150 步，CE 飙至 8–15，
    迫使随机翻号对照 random_sign_merge 因抵消破坏性 ΔW 而安全退回底座 (0.7656) 击败 TIES (0.5625)。
  - 本代 (v93) 在完全相同的 3 专家 (WS0, WS1_dup, BS) 与 640 篇 AG_News (320/128/192) 上做 3 组受控对比:
      A) `unanchored_v91_scale`   (无锚定 + scale ∈ [0.5..2.0])         ← 复现 v91
      B) `unanchored_small_scale` (无锚定 + scale ∈ [0.05..1.5])        ← 仅缩步长能否救回？
      C) `kl_anchored_submoe_ties` (KL-to-base 锚定 + L2 ΔW 正则 + 仅局部 2 类 masked CE + scale ∈ [0.05..1.5])
         ← 同步消除“反类抑制偏置”，并配 `ties_uniform` / `naive_weight_avg` / `random_sign_merge` / `base_frozen` / `best_single_val` / `joint_upper_bound` 全基线!
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
SMALL_SCALES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.25, 1.5)
DENSITIES = (0.3, 0.5, 0.8, 1.0)


def kl_l2_anchor_loss(
    logits: torch.Tensor,
    base_logits: torch.Tensor,
    targets: torch.Tensor,
    allowed_classes: Sequence[int],
    delta_w1: torch.Tensor,
    delta_w2: torch.Tensor,
    lambda_kl: float = 1.0,
    lambda_l2: float = 5e-3,
    use_masked_ce: bool = True,
) -> torch.Tensor:
    """锚定专家训练损失: 可选局部类掩码 CE + KL(expert || base) 锚定 + L2 ΔW 正则。"""
    if use_masked_ce:
        # 仅在专家可见的类子集内计算判别 CE，避免强行把盲区类压到 -∞!
        mask = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(list(allowed_classes), dtype=torch.long, device=logits.device)
        mask[:, idx] = 0.0
        ce = F.cross_entropy(logits + mask, targets)
    else:
        ce = F.cross_entropy(logits, targets)
    p_base = F.softmax(base_logits.detach(), dim=-1)
    log_p = F.log_softmax(logits, dim=-1)
    kl = F.kl_div(log_p, p_base, reduction="batchmean")
    l2 = delta_w1.pow(2).sum() + delta_w2.pow(2).sum()
    return ce + lambda_kl * kl + lambda_l2 * l2


def functional_similarity_weights(
    expert_outputs: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    flats = [F.normalize(o.detach().float().reshape(-1), dim=0, eps=eps) for o in expert_outputs]
    mat = torch.stack(flats, dim=0)
    sim = (mat @ mat.t()).clamp(min=-1.0, max=1.0)
    row_mass = sim.clamp(min=0.0).sum(dim=1).clamp(min=eps)
    inv = 1.0 / row_mass
    return inv / inv.sum(), sim


def ties_merge_deltas(
    deltas: Sequence[Dict[str, torch.Tensor]],
    weights: torch.Tensor,
    density: float = 0.5,
    scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    k = len(deltas)
    w = weights.detach().float()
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


def _train_delta(
    x_tr, y_tr, mask, base_w, hw, hb, allowed_classes,
    anchored: bool = False, lambda_kl: float = 1.0, lambda_l2: float = 5e-3,
    x_va=None, y_va=None, rank=16, steps=150, lr=1e-2, seed=0, device="cpu",
):
    torch.manual_seed(seed)
    d_in, d_ff = base_w["w1"].shape[1], base_w["w1"].shape[0]
    d_out = base_w["w2"].shape[0]
    a1 = nn.Parameter(torch.randn(rank, d_in, device=device) * 0.02)
    b1 = nn.Parameter(torch.zeros(d_ff, rank, device=device))
    a2 = nn.Parameter(torch.randn(rank, d_ff, device=device) * 0.02)
    b2 = nn.Parameter(torch.zeros(d_out, rank, device=device))

    xs, ys = x_tr[mask].to(device), y_tr[mask].to(device)
    w1_0, b1_0 = base_w["w1"].to(device), base_w["b1"].to(device)
    w2_0, b2_0 = base_w["w2"].to(device), base_w["b2"].to(device)
    ln_w, ln_b = base_w["ln_w"].to(device), base_w["ln_b"].to(device)
    hw_d, hb_d = hw.to(device), hb.to(device)

    with torch.no_grad():
        h_base = _ffn_forward(xs, w1_0, b1_0, w2_0, b2_0, ln_w, ln_b)
        base_logits = F.linear(h_base, hw_d, hb_d)

    opt = torch.optim.AdamW([a1, b1, a2, b2], lr=lr, weight_decay=1e-2)
    best_va, best_d = float("inf"), None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        dw1, dw2 = b1 @ a1, b2 @ a2
        h = _ffn_forward(xs, w1_0 + dw1, b1_0, w2_0 + dw2, b2_0, ln_w, ln_b)
        logits = F.linear(h, hw_d, hb_d)
        if anchored:
            loss = kl_l2_anchor_loss(
                logits, base_logits, ys, allowed_classes, dw1, dw2,
                lambda_kl=lambda_kl, lambda_l2=lambda_l2, use_masked_ce=True,
            )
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


def _eval(x, y, base_w, delta, hw, hb):
    with torch.no_grad():
        h = _ffn_forward(x, base_w["w1"] + delta["w1"], base_w["b1"], base_w["w2"] + delta["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
        logits = F.linear(h, hw, hb)
        return float((logits.argmax(-1) == y).float().mean().item()), float(F.cross_entropy(logits, y).item()), logits


def _select_ties_on_val(deltas, weights, x_va, y_va, base_w, hw, hb, scales):
    best_ce, best_d, best_cfg = float("inf"), None, (1.0, scales[0])
    for dens in DENSITIES:
        rd = ties_merge_deltas(deltas, weights, density=dens, scale=1.0)
        for sc in scales:
            cd = {n: t * sc for n, t in rd.items()}
            _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
            if vce < best_ce:
                best_ce, best_d, best_cfg = vce, cd, (dens, sc)
    return best_d, best_cfg, best_ce


def run_seed(bundle: Dict[str, torch.Tensor], seed: int, device: str) -> Dict:
    x, y = bundle["pre_ffn"], bundle["labels"]
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(int(x.shape[0]), 0.50, 0.20, seed=42)
    base_w = {k: bundle[k] for k in ("w1", "b1", "w2", "b2", "ln_w", "ln_b")}
    hw, hb = _fit_shared_head(x[tr_idx], y[tr_idx], base_w)
    zero_d = {"w1": torch.zeros_like(base_w["w1"]), "w2": torch.zeros_like(base_w["w2"])}

    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_va, y_va = x[va_idx], y[va_idx]
    x_te, y_te = x[te_idx], y[te_idx]
    mask_ws = (y_tr == 0) | (y_tr == 1)
    mask_bs = (y_tr == 2) | (y_tr == 3)

    base_acc, base_ce, base_log = _eval(x_te, y_te, base_w, zero_d, hw, hb)
    with torch.no_grad():
        h_base_p = _ffn_forward(x_tr[:64], base_w["w1"], base_w["b1"], base_w["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])

    def _run_pool(anchored: bool, scales: Sequence[float], tag: str):
        d0 = _train_delta(x_tr, y_tr, mask_ws, base_w, hw, hb, (0, 1), anchored=anchored, seed=seed * 100 + 1, device=device)
        d1 = _train_delta(x_tr, y_tr, mask_ws, base_w, hw, hb, (0, 1), anchored=anchored, seed=seed * 100 + 2, device=device)
        d2 = _train_delta(x_tr, y_tr, mask_bs, base_w, hw, hb, (2, 3), anchored=anchored, seed=seed * 100 + 3, device=device)
        deltas = [d0, d1, d2]
        va_accs, te_accs, te_ces, te_logs, probes = [], [], [], [], []
        for d in deltas:
            va_a, _, _ = _eval(x_va, y_va, base_w, d, hw, hb)
            ta, tc, tl = _eval(x_te, y_te, base_w, d, hw, hb)
            va_accs.append(va_a); te_accs.append(ta); te_ces.append(tc); te_logs.append(tl)
            with torch.no_grad():
                hp = _ffn_forward(x_tr[:64], base_w["w1"] + d["w1"], base_w["b1"], base_w["w2"] + d["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
                probes.append(hp - h_base_p)

        bs_i = int(np.argmax(va_accs))
        sim_w, sim_mat = functional_similarity_weights(probes)
        naive_d = {n: torch.stack([d[n] for d in deltas], dim=0).mean(0) for n in deltas[0].keys()}
        g = torch.Generator().manual_seed(seed + 999)
        rw = torch.rand(3, generator=g); rw = rw / rw.sum()
        rand_d = {n: sum(rw[i] * deltas[i][n] * torch.where(torch.rand(deltas[i][n].shape, generator=g) < 0.5, -1.0, 1.0) for i in range(3)) for n in deltas[0].keys()}
        unif_w = torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3])
        tu_d, tu_cfg, _ = _select_ties_on_val(deltas, unif_w, x_va, y_va, base_w, hw, hb, scales)
        g3_d, g3_cfg, _ = _select_ties_on_val(deltas, sim_w, x_va, y_va, base_w, hw, hb, scales)

        nv_a, nv_c, nv_l = _eval(x_te, y_te, base_w, naive_d, hw, hb)
        rn_a, rn_c, rn_l = _eval(x_te, y_te, base_w, rand_d, hw, hb)
        tu_a, tu_c, tu_l = _eval(x_te, y_te, base_w, tu_d, hw, hb)
        g3_a, g3_c, g3_l = _eval(x_te, y_te, base_w, g3_d, hw, hb)
        ens_l = torch.stack(te_logs, dim=0).mean(0)
        ens_a = float((ens_l.argmax(-1) == y_te).float().mean().item())
        ens_c = float(F.cross_entropy(ens_l, y_te).item())
        beta = float((~torch.stack([l.argmax(-1) == y_te for l in te_logs], dim=0).any(0)).float().mean().item())
        dw_norm = float(torch.sqrt(g3_d["w1"].pow(2).sum() + g3_d["w2"].pow(2).sum()).item())
        exp_norm = float(np.mean([torch.sqrt(d["w1"].pow(2).sum() + d["w2"].pow(2).sum()).item() for d in deltas]))

        g3_corr = (g3_l.argmax(-1) == y_te).float().numpy()
        g3_ce_v = F.cross_entropy(g3_l, y_te, reduction="none").numpy()
        return {
            "tag": tag,
            "cfg": {"density": g3_cfg[0], "scale": g3_cfg[1]},
            "sim_weights": [round(float(v), 4) for v in sim_w.tolist()],
            "sim_ws0_ws1": float(sim_mat[0, 1].item()),
            "expert_accs": te_accs,
            "expert_ces": te_ces,
            "expert_mean_fro_norm": exp_norm,
            "merged_delta_fro_norm": dw_norm,
            "beta": beta,
            "arms": {
                "best_single_val": {"acc": te_accs[bs_i], "ce": te_ces[bs_i]},
                "output_ensemble_avg": {"acc": ens_a, "ce": ens_c},
                "naive_weight_avg": {"acc": nv_a, "ce": nv_c},
                "ties_uniform": {"acc": tu_a, "ce": tu_c},
                "random_sign_merge": {"acc": rn_a, "ce": rn_c},
                "g3_submoe_ties": {"acc": g3_a, "ce": g3_c},
            },
            "ci_vs_base_acc": paired_bootstrap_ci(g3_corr, (base_log.argmax(-1) == y_te).float().numpy(), n_boot=2000, seed=10 + seed),
            "ci_vs_base_ce": paired_bootstrap_ci(g3_ce_v, F.cross_entropy(base_log, y_te, reduction="none").numpy(), n_boot=2000, seed=20 + seed, higher_is_better=False),
            "ci_vs_best_single_acc": paired_bootstrap_ci(g3_corr, (te_logs[bs_i].argmax(-1) == y_te).float().numpy(), n_boot=2000, seed=30 + seed),
            "ci_vs_naive_acc": paired_bootstrap_ci(g3_corr, (nv_l.argmax(-1) == y_te).float().numpy(), n_boot=2000, seed=40 + seed),
            "ci_vs_random_acc": paired_bootstrap_ci(g3_corr, (rn_l.argmax(-1) == y_te).float().numpy(), n_boot=2000, seed=50 + seed),
            "ci_vs_ties_uniform_acc": paired_bootstrap_ci(g3_corr, (tu_l.argmax(-1) == y_te).float().numpy(), n_boot=2000, seed=60 + seed),
        }

    # A: v91 复现 (无锚定 + scale>=0.5)
    arm_a = _run_pool(anchored=False, scales=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0), tag="unanchored_v91_scale")
    # B: 仅缩步长 (无锚定 + scale∈[0.05..1.5])
    arm_b = _run_pool(anchored=False, scales=SMALL_SCALES, tag="unanchored_small_scale")
    # C: KL+L2+局部类掩码 CE 锚定 + scale∈[0.05..1.5]
    arm_c = _run_pool(anchored=True, scales=SMALL_SCALES, tag="kl_anchored_submoe_ties")

    joint_d = _train_delta(
        x_tr, y_tr, torch.ones_like(y_tr, dtype=torch.bool), base_w, hw, hb, (0, 1, 2, 3),
        anchored=False, x_va=x_va, y_va=y_va, seed=seed * 100 + 99, device=device,
    )
    ja, jc, _ = _eval(x_te, y_te, base_w, joint_d, hw, hb)
    return {
        "seed": seed,
        "base_frozen": {"acc": base_acc, "ce": base_ce},
        "joint_upper_bound": {"acc": ja, "ce": jc},
        "conditions": {"A_unanchored_v91_scale": arm_a, "B_unanchored_small_scale": arm_b, "C_kl_anchored_submoe_ties": arm_c},
    }


def main() -> None:
    print("=" * 78)
    print("V93.0 — G3-v2 锚定正则 + 小步长 scale 消融 (消解反类抑制偏置碰撞)")
    print("=" * 78)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    runs = [run_seed(bundle, s, device) for s in SEEDS]

    base_acc_m = statistics.median([r["base_frozen"]["acc"] for r in runs])
    base_ce_m = statistics.median([r["base_frozen"]["ce"] for r in runs])
    joint_acc_m = statistics.median([r["joint_upper_bound"]["acc"] for r in runs])
    joint_ce_m = statistics.median([r["joint_upper_bound"]["ce"] for r in runs])
    print(f"基线 base_frozen: acc={base_acc_m:.4f}, CE={base_ce_m:.4f} | joint_upper_bound: acc={joint_acc_m:.4f}, CE={joint_ce_m:.4f}\n")

    summary = {}
    for cond in ("A_unanchored_v91_scale", "B_unanchored_small_scale", "C_kl_anchored_submoe_ties"):
        cs = [r["conditions"][cond] for r in runs]
        g3_acc = statistics.median([c["arms"]["g3_submoe_ties"]["acc"] for c in cs])
        g3_ce = statistics.median([c["arms"]["g3_submoe_ties"]["ce"] for c in cs])
        nv_acc = statistics.median([c["arms"]["naive_weight_avg"]["acc"] for c in cs])
        nv_ce = statistics.median([c["arms"]["naive_weight_avg"]["ce"] for c in cs])
        bs_acc = statistics.median([c["arms"]["best_single_val"]["acc"] for c in cs])
        rn_acc = statistics.median([c["arms"]["random_sign_merge"]["acc"] for c in cs])
        rn_ce = statistics.median([c["arms"]["random_sign_merge"]["ce"] for c in cs])
        tu_acc = statistics.median([c["arms"]["ties_uniform"]["acc"] for c in cs])
        tu_ce = statistics.median([c["arms"]["ties_uniform"]["ce"] for c in cs])
        en_acc = statistics.median([c["arms"]["output_ensemble_avg"]["acc"] for c in cs])
        exp_ce = statistics.median([statistics.mean(c["expert_ces"]) for c in cs])
        sc_med = statistics.median([c["cfg"]["scale"] for c in cs])
        wins_base_ce = sum(1 for c in cs if c["ci_vs_base_ce"]["ci_low"] > 0)
        wins_base_acc = sum(1 for c in cs if c["ci_vs_base_acc"]["ci_low"] > 0)
        wins_bs = sum(1 for c in cs if c["ci_vs_best_single_acc"]["ci_low"] > 0)
        wins_nv = sum(1 for c in cs if c["ci_vs_naive_acc"]["ci_low"] > 0)
        wins_rn = sum(1 for c in cs if c["ci_vs_random_acc"]["ci_low"] > 0)
        summary[cond] = {
            "expert_mean_ce_median": exp_ce,
            "scale_median": sc_med,
            "g3_acc_median": g3_acc, "g3_ce_median": g3_ce,
            "naive_acc_median": nv_acc, "naive_ce_median": nv_ce,
            "best_single_val_acc_median": bs_acc,
            "output_ensemble_acc_median": en_acc,
            "ties_uniform_acc_median": tu_acc, "ties_uniform_ce_median": tu_ce,
            "random_sign_acc_median": rn_acc, "random_sign_ce_median": rn_ce,
            "wins_vs_base_acc_ci": wins_base_acc, "wins_vs_base_ce_ci": wins_base_ce,
            "wins_vs_best_single_ci": wins_bs, "wins_vs_naive_ci": wins_nv, "wins_vs_random_ci": wins_rn,
            "mean_merged_fro_norm": statistics.mean([c["merged_delta_fro_norm"] for c in cs]),
            "mean_expert_fro_norm": statistics.mean([c["expert_mean_fro_norm"] for c in cs]),
        }
        print(
            f"[{cond}] exp_CE={exp_ce:.3f} sc_med={sc_med:.2f} | "
            f"G3={g3_acc:.4f} (CE {g3_ce:.4f}) | naive={nv_acc:.4f} (CE {nv_ce:.4f}) | "
            f"tu={tu_acc:.4f} (CE {tu_ce:.4f}) | bs={bs_acc:.4f} | ens={en_acc:.4f} | rand={rn_acc:.4f} (CE {rn_ce:.4f})\n"
            f"   wins(CI>0 /5): vs_base_acc={wins_base_acc} vs_base_ce={wins_base_ce} vs_bs={wins_bs} vs_naive={wins_nv} vs_rand={wins_rn}"
        )

    sc = summary["C_kl_anchored_submoe_ties"]
    c_ce_cured = sc["expert_mean_ce_median"] < 3.0 and sc["g3_ce_median"] < base_ce_m
    c_beats_base_ce = sc["wins_vs_base_ce_ci"] >= 3
    c_beats_base_acc = sc["g3_acc_median"] > base_acc_m and sc["wins_vs_base_acc_ci"] >= 3
    c_beats_bs = sc["wins_vs_best_single_ci"] >= 3
    c_beats_nv = sc["wins_vs_naive_ci"] >= 3
    c_beats_rn = sc["wins_vs_random_ci"] >= 3
    c_dw = sc["mean_merged_fro_norm"] > 0.0

    if c_beats_base_acc and c_beats_bs and c_beats_nv and c_beats_rn and c_dw:
        verdict = "G3_ANCHORED_PASS"
    elif c_ce_cured and c_beats_base_ce and sc["g3_acc_median"] >= base_acc_m:
        verdict = "G3_ANCHORED_CALIBRATION_CURED_PARTIAL"
    else:
        verdict = "G3_ANCHORED_FAIL"
    print(f"\n裁决: {verdict} (ce_cured={c_ce_cured}, beats_base_ce={c_beats_base_ce}, beats_base_acc={c_beats_base_acc}, bs={c_beats_bs}, nv={c_beats_nv}, rn={c_beats_rn})")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "93.0",
        "slug": "v93_g3_anchored_ties",
        "script_sha256": sha,
        "verdict": verdict,
        "base_frozen": {"acc_median": base_acc_m, "ce_median": base_ce_m},
        "joint_upper_bound": {"acc_median": joint_acc_m, "ce_median": joint_ce_m},
        "summary": summary,
        "criteria_C": {
            "ce_cured_under_3_and_below_base": c_ce_cured,
            "beats_base_ce_3of5_ci": c_beats_base_ce,
            "beats_base_acc_3of5_ci": c_beats_base_acc,
            "beats_best_single_3of5_ci": c_beats_bs,
            "beats_naive_3of5_ci": c_beats_nv,
            "beats_random_3of5_ci": c_beats_rn,
            "real_nonzero_weight_delta": c_dw,
        },
        "runs": runs,
    }
    res_dir = THIS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"写入: {dst}")


if __name__ == "__main__":
    main()
