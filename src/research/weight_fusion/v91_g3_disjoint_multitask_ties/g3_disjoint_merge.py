"""V91.0 — G3-v2 强分化多任务场景: 严格互有盲区 + 2:1 冗余簇下的 Sub-MoE + TIES 权重合并。

承接 v87.0 (G3_V2_FAIL):
  - v87 的瓶颈在于共享冻结 BERT-L4 基线已达 0.7604，且 4 专家都见过全部 4 类 (主类 1.0 / 其余 0.05)，
    分化太弱，且 best_single 按 test argmax 产生乐观上界。
  - 本代 (v91) 构造**强分化、互有盲区且带 2:1 冗余簇**的真实专家池 (共享同一预训练 BERT-L4 第 3 层 FFN):
      * E_0 (WS):     仅在 {World=0, Sports=1} 训练 —— 对 {Business=2, Sci-Tech=3} **完全盲区 (0 样本)**!
      * E_1 (WS_dup): 独立种子重复训练于 {World=0, Sports=1} —— 形成 **2:1 冗余簇**, 考验 Sub-MoE 去重加权!
      * E_2 (BS):     仅在 {Business=2, Sci-Tech=3} 训练 —— 对 {World=0, Sports=1} **完全盲区 (0 样本)**!
  - 同时补齐 `ties_uniform` (去 Sub-MoE 加权消融)、`best_single_val` (仅在 val 选最优单专家, 去乐观偏倚)、
    `joint_upper_bound` (按 val CE 早停防过拟合) 与 `output_ensemble_avg` (测 β 共同错误尾)。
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


def _train_subset_delta(
    x_tr, y_tr, mask, base_w, head_w, head_b,
    x_va=None, y_va=None, rank=16, steps=150, lr=1e-2, seed=0, device="cpu",
):
    torch.manual_seed(seed)
    d_in, d_ff = base_w["w1"].shape[1], base_w["w1"].shape[0]
    d_out = base_w["w2"].shape[0]
    a1 = nn.Parameter(torch.randn(rank, d_in, device=device) * 0.02)
    b1 = nn.Parameter(torch.zeros(d_ff, rank, device=device))
    a2 = nn.Parameter(torch.randn(rank, d_ff, device=device) * 0.02)
    b2 = nn.Parameter(torch.zeros(d_out, rank, device=device))

    xs = x_tr[mask].to(device)
    ys = y_tr[mask].to(device)
    w1_0, b1_0 = base_w["w1"].to(device), base_w["b1"].to(device)
    w2_0, b2_0 = base_w["w2"].to(device), base_w["b2"].to(device)
    ln_w, ln_b = base_w["ln_w"].to(device), base_w["ln_b"].to(device)
    hw, hb = head_w.to(device), head_b.to(device)

    opt = torch.optim.AdamW([a1, b1, a2, b2], lr=lr, weight_decay=1e-2)
    best_va = float("inf")
    best_d = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        h = _ffn_forward(xs, w1_0 + b1 @ a1, b1_0, w2_0 + b2 @ a2, b2_0, ln_w, ln_b)
        loss = F.cross_entropy(F.linear(h, hw, hb), ys)
        loss.backward()
        opt.step()
        if x_va is not None and (step % 10 == 0 or step == steps - 1):
            with torch.no_grad():
                hv = _ffn_forward(x_va.to(device), w1_0 + b1 @ a1, b1_0, w2_0 + b2 @ a2, b2_0, ln_w, ln_b)
                va_ce = float(F.cross_entropy(F.linear(hv, hw, hb), y_va.to(device)).item())
                if va_ce < best_va:
                    best_va = va_ce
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


def run_seed(bundle: Dict[str, torch.Tensor], seed: int, device: str) -> Dict:
    x, y = bundle["pre_ffn"], bundle["labels"]
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(int(x.shape[0]), 0.50, 0.20, seed=42)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)
    base_w = {k: bundle[k] for k in ("w1", "b1", "w2", "b2", "ln_w", "ln_b")}
    hw, hb = _fit_shared_head(x[tr_idx], y[tr_idx], base_w)
    zero_d = {"w1": torch.zeros_like(base_w["w1"]), "w2": torch.zeros_like(base_w["w2"])}

    x_tr, y_tr = x[tr_idx], y[tr_idx]
    x_va, y_va = x[va_idx], y[va_idx]
    x_te, y_te = x[te_idx], y[te_idx]

    base_acc, base_ce, base_logits = _eval(x_te, y_te, base_w, zero_d, hw, hb)

    # 3 专家强分化 + 2:1 冗余簇: E0=WS, E1=WS_dup, E2=BS (绝对零跨组样本!)
    mask_ws = (y_tr == 0) | (y_tr == 1)
    mask_bs = (y_tr == 2) | (y_tr == 3)
    d_ws0 = _train_subset_delta(x_tr, y_tr, mask_ws, base_w, hw, hb, seed=seed * 100 + 1, device=device)
    d_ws1 = _train_subset_delta(x_tr, y_tr, mask_ws, base_w, hw, hb, seed=seed * 100 + 2, device=device)
    d_bs = _train_subset_delta(x_tr, y_tr, mask_bs, base_w, hw, hb, seed=seed * 100 + 3, device=device)
    deltas = [d_ws0, d_ws1, d_bs]
    names = ["expert_ws0", "expert_ws1_dup", "expert_bs"]

    exp_va_accs, exp_te_accs, exp_te_ces, exp_te_logits, probe_outs = [], [], [], [], []
    with torch.no_grad():
        h_base_p = _ffn_forward(x_tr[:64], base_w["w1"], base_w["b1"], base_w["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
    for d in deltas:
        va_a, _, _ = _eval(x_va, y_va, base_w, d, hw, hb)
        te_a, te_c, te_l = _eval(x_te, y_te, base_w, d, hw, hb)
        exp_va_accs.append(va_a)
        exp_te_accs.append(te_a)
        exp_te_ces.append(te_c)
        exp_te_logits.append(te_l)
        with torch.no_grad():
            hp = _ffn_forward(x_tr[:64], base_w["w1"] + d["w1"], base_w["b1"], base_w["w2"] + d["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
            probe_outs.append(hp - h_base_p)

    # 严格在 val 上选最优单专家 (零 test 选择偏倚!)
    best_s_idx = int(np.argmax(exp_va_accs))
    bs_acc, bs_ce, bs_logits = exp_te_accs[best_s_idx], exp_te_ces[best_s_idx], exp_te_logits[best_s_idx]

    # 输出级平均 (MoA) & β 墙
    ens_logits = torch.stack(exp_te_logits, dim=0).mean(dim=0)
    ens_acc = float((ens_logits.argmax(-1) == y_te).float().mean().item())
    ens_ce = float(F.cross_entropy(ens_logits, y_te).item())
    any_ok = torch.stack([l.argmax(-1) == y_te for l in exp_te_logits], dim=0).any(dim=0)
    beta = float((~any_ok).float().mean().item())

    # 朴素平均 (被 2:1 WS 簇劫持!)
    naive_d = {n: torch.stack([d[n] for d in deltas], dim=0).mean(0) for n in deltas[0].keys()}
    naive_acc, naive_ce, naive_logits = _eval(x_te, y_te, base_w, naive_d, hw, hb)

    # 阴性对照: 随机翻号 + 随机加权
    g = torch.Generator().manual_seed(seed + 999)
    rw = torch.rand(3, generator=g); rw = rw / rw.sum()
    rand_d = {}
    for n in deltas[0].keys():
        rand_d[n] = sum(rw[i] * deltas[i][n] * torch.where(torch.rand(deltas[i][n].shape, generator=g) < 0.5, -1.0, 1.0) for i in range(3))
    rand_acc, rand_ce, rand_logits = _eval(x_te, y_te, base_w, rand_d, hw, hb)

    # 消融: ties_uniform (等权 1/3, 无 Sub-MoE 冗余去重!)
    unif_w = torch.tensor([1.0 / 3, 1.0 / 3, 1.0 / 3])
    best_u_ce, best_u_d = float("inf"), None
    for dens in (0.3, 0.5, 0.8, 1.0):
        rd = ties_merge_deltas(deltas, unif_w, density=dens, scale=1.0)
        for sc in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            cd = {n: t * sc for n, t in rd.items()}
            _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
            if vce < best_u_ce:
                best_u_ce, best_u_d = vce, cd
    tu_acc, tu_ce, tu_logits = _eval(x_te, y_te, base_w, best_u_d, hw, hb)

    # G3-v2: Sub-MoE 功能相似性冗余反比加权 + TIES 符号冲突消解 (仅在 val CE 选超参!)
    sim_w, sim_mat = functional_similarity_weights(probe_outs)
    best_g_ce, best_g_d, best_cfg = float("inf"), None, (1.0, 1.0)
    for dens in (0.3, 0.5, 0.8, 1.0):
        rd = ties_merge_deltas(deltas, sim_w, density=dens, scale=1.0)
        for sc in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            cd = {n: t * sc for n, t in rd.items()}
            _, vce, _ = _eval(x_va, y_va, base_w, cd, hw, hb)
            if vce < best_g_ce:
                best_g_ce, best_g_d, best_cfg = vce, cd, (dens, sc)
    g3_acc, g3_ce, g3_logits = _eval(x_te, y_te, base_w, best_g_d, hw, hb)

    # 联合上界 (严格 val CE 早停防过拟合)
    joint_d = _train_subset_delta(
        x_tr, y_tr, torch.ones_like(y_tr, dtype=torch.bool), base_w, hw, hb,
        x_va=x_va, y_va=y_va, seed=seed * 100 + 99, device=device,
    )
    joint_acc, joint_ce, _ = _eval(x_te, y_te, base_w, joint_d, hw, hb)

    dw_norm = float(torch.sqrt(best_g_d["w1"].pow(2).sum() + best_g_d["w2"].pow(2).sum()).item())
    g3_c = (g3_logits.argmax(-1) == y_te).float().numpy()
    bs_c = (bs_logits.argmax(-1) == y_te).float().numpy()
    nv_c = (naive_logits.argmax(-1) == y_te).float().numpy()
    rn_c = (rand_logits.argmax(-1) == y_te).float().numpy()
    tu_c = (tu_logits.argmax(-1) == y_te).float().numpy()
    ba_c = (base_logits.argmax(-1) == y_te).float().numpy()

    return {
        "seed": seed,
        "split": split_info,
        "sim_weights": {n: round(float(v), 4) for n, v in zip(names, sim_w.tolist())},
        "sim_ws0_ws1": float(sim_mat[0, 1].item()),
        "sim_ws0_bs": float(sim_mat[0, 2].item()),
        "best_cfg_val": {"density": best_cfg[0], "scale": best_cfg[1]},
        "merged_delta_fro_norm": dw_norm,
        "beta_joint_error_rate": beta,
        "breaks_beta_wall": bool((1.0 - g3_acc) < beta),
        "best_single_val_name": names[best_s_idx],
        "arms": {
            "base_frozen": {"acc": base_acc, "ce": base_ce},
            "expert_ws0": {"acc": exp_te_accs[0], "ce": exp_te_ces[0]},
            "expert_ws1_dup": {"acc": exp_te_accs[1], "ce": exp_te_ces[1]},
            "expert_bs": {"acc": exp_te_accs[2], "ce": exp_te_ces[2]},
            "best_single_val": {"acc": bs_acc, "ce": bs_ce},
            "output_ensemble_avg": {"acc": ens_acc, "ce": ens_ce},
            "naive_weight_avg": {"acc": naive_acc, "ce": naive_ce},
            "ties_uniform": {"acc": tu_acc, "ce": tu_ce},
            "random_sign_merge": {"acc": rand_acc, "ce": rand_ce},
            "g3_submoe_ties": {"acc": g3_acc, "ce": g3_ce},
            "joint_upper_bound": {"acc": joint_acc, "ce": joint_ce},
        },
        "ci_vs_best_single_acc": paired_bootstrap_ci(g3_c, bs_c, n_boot=2000, seed=42 + seed),
        "ci_vs_naive_avg_acc": paired_bootstrap_ci(g3_c, nv_c, n_boot=2000, seed=142 + seed),
        "ci_vs_random_merge_acc": paired_bootstrap_ci(g3_c, rn_c, n_boot=2000, seed=242 + seed),
        "ci_vs_ties_uniform_acc": paired_bootstrap_ci(g3_c, tu_c, n_boot=2000, seed=342 + seed),
        "ci_vs_base_acc": paired_bootstrap_ci(g3_c, ba_c, n_boot=2000, seed=442 + seed),
    }


def main() -> None:
    print("=" * 78)
    print("V91.0 — 强分化盲区 + 2:1 冗余簇场景下的 Sub-MoE + TIES 权重合并 (G3-v2)")
    print("=" * 78)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    runs = [run_seed(bundle, s, device) for s in SEEDS]

    for r in runs:
        a = r["arms"]
        print(
            f"  [s{r['seed']}] w={list(r['sim_weights'].values())} | "
            f"ws={a['expert_ws0']['acc']:.3f} bs={a['expert_bs']['acc']:.3f} "
            f"naive={a['naive_weight_avg']['acc']:.3f} ties_u={a['ties_uniform']['acc']:.3f} "
            f"G3={a['g3_submoe_ties']['acc']:.3f} (CE {a['g3_submoe_ties']['ce']:.3f}) "
            f"joint={a['joint_upper_bound']['acc']:.3f} | β={r['beta_joint_error_rate']:.3f}"
        )

    arm_names = list(runs[0]["arms"].keys())
    summary = {}
    print("\n" + f"{'arm':>22} | {'acc_med':>8} | {'ce_med':>8}")
    print("-" * 44)
    for name in arm_names:
        am = statistics.median([r["arms"][name]["acc"] for r in runs])
        cm = statistics.median([r["arms"][name]["ce"] for r in runs])
        summary[name] = {"acc_median": am, "ce_median": cm}
        print(f"{name:>22} | {am:>8.4f} | {cm:>8.4f}")

    beta_med = statistics.median([r["beta_joint_error_rate"] for r in runs])
    g3_err = 1.0 - summary["g3_submoe_ties"]["acc_median"]
    c1 = sum(1 for r in runs if r["ci_vs_best_single_acc"]["ci_low"] > 0) >= 3
    c2 = sum(1 for r in runs if r["ci_vs_naive_avg_acc"]["ci_low"] > 0) >= 3
    c3 = sum(1 for r in runs if r["ci_vs_random_merge_acc"]["ci_low"] > 0) >= 3
    c_submoe = sum(1 for r in runs if r["ci_vs_ties_uniform_acc"]["ci_low"] > 0) >= 3
    c4 = all(r["merged_delta_fro_norm"] > 0 for r in runs)

    if c1 and c2 and c3 and c4:
        verdict = "G3_DISJOINT_PASS"
    elif c1 and c3 and c4:
        verdict = "G3_DISJOINT_PARTIAL"
    else:
        verdict = "G3_DISJOINT_FAIL"

    print(f"\nSub-MoE 权重中位: WS0={statistics.median([r['sim_weights']['expert_ws0'] for r in runs]):.3f}, "
          f"WS1={statistics.median([r['sim_weights']['expert_ws1_dup'] for r in runs]):.3f}, "
          f"BS={statistics.median([r['sim_weights']['expert_bs'] for r in runs]):.3f}")
    print(f"sim(WS0,WS1)={statistics.median([r['sim_ws0_ws1'] for r in runs]):.3f} vs sim(WS0,BS)={statistics.median([r['sim_ws0_bs'] for r in runs]):.3f}")
    print(f"β={beta_med:.4f} (oracle {1-beta_med:.4f}), G3 err={g3_err:.4f}, breaks_beta={g3_err < beta_med}")
    print(f"裁决: {verdict} (C1_vs_best={c1}, C2_vs_naive={c2}, C3_vs_rand={c3}, SubMoE_vs_unif={c_submoe}, C4_dw={c4})")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "91.0",
        "slug": "v91_g3_disjoint_multitask_ties",
        "script_sha256": sha,
        "verdict": verdict,
        "protocol": {
            "backbone": "google/bert_uncased_L-4_H-256_A-4 layer[3] real FFN",
            "dataset": "AG_News 640 balanced (320/128/192 doc-level zero overlap)",
            "experts": "3 strictly disjoint/redundant rank-16 experts: WS0 {0,1}, WS1_dup {0,1}, BS {2,3}",
            "selection": "best_single selected on val; TIES density/scale selected on val CE; joint early-stopped on val CE",
            "seeds": list(SEEDS),
        },
        "summary": summary,
        "beta_wall_median": beta_med,
        "g3_error_median": g3_err,
        "breaks_beta_wall": bool(g3_err < beta_med),
        "criteria": {
            "C1_beats_best_single_val_3of5_ci": c1,
            "C2_beats_naive_weight_avg_3of5_ci": c2,
            "C3_beats_random_merge_3of5_ci": c3,
            "C_ablation_submoe_beats_ties_uniform_3of5_ci": c_submoe,
            "C4_real_nonzero_weight_delta": c4,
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
