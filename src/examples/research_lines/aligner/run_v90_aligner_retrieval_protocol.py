"""V90.0 — 等容量 + 内容级留出语义对齐新协议（主判据改为检索 Recall@K 与单位球余弦）。

承接 v88.0 的核心发现与口径修正:
  - v88 暴露出旧单位球 MSE 与未归一化常值均值地板 (0.003906) 数值重合，掩盖了真实语义对齐信号;
  - 本代 (v90) 彻底将主判据迁移至**检索 Recall@1 / Recall@5** 与**单位球余弦 (Cos)**，
    早停选模也改用验证集 **val Recall@1 (tie-break: val Cos)**，不再使用 MSE 地板判据;
  - 复用 v88 缓存的 640 篇真实 AG_News 文档三异构输入 (BERT-L4 256d + TinyBERT 312d + Qwen2.5-0.5B 896d)
    与独立第 4 模型 all-MiniLM-L6-v2 语义目标 (320/128/192 内容级零重叠);
  - 严格等容量对 attn (769,792) ≡ mix_n1 (769,792), 5 配对种子 + 逐文档 Bootstrap 95% CI。
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS = Path(__file__).resolve().parent
SRC_ROOT = THIS.parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hetero_moe.eval import SplitGuard, paired_bootstrap_ci
from research._primitives.aligners import CrossArchAttnAligner, CrossArchMeanAligner
from research.aligner.v13_mixture import MixtureAligner
from research.aligner.v88_capacity_content_align.task import (
    centered_cka,
    exact_param_count,
    retrieval_recall_at_k,
)
from research.aligner.v90_aligner_retrieval_protocol.protocol import unit_centroid_cosine

CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
BUNDLE_PATH = CACHE_DIR / "v88_real_3backbone_minilm_agnews640.pt"

D_SHARED = 256
SEEDS = (0, 1, 2, 3, 4)
STEPS = 220
LR = 1.5e-3
WEIGHT_DECAY = 1e-2


def _build_aligner(arm: str, dims: List[int]) -> nn.Module:
    if arm == "linear_frozen":
        m = CrossArchMeanAligner(modal_dims=dims, d_shared=D_SHARED)
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    if arm == "mean":
        return CrossArchMeanAligner(modal_dims=dims, d_shared=D_SHARED)
    if arm == "attn":
        return CrossArchAttnAligner(modal_dims=dims, d_shared=D_SHARED, num_heads=4)
    if arm in ("mix_n1", "shuffled_pair_mix_n1"):
        return MixtureAligner(modal_dims=dims, d_shared=D_SHARED, n_shared_experts=1, num_heads=4)
    if arm == "mix_n4":
        return MixtureAligner(modal_dims=dims, d_shared=D_SHARED, n_shared_experts=4, num_heads=4)
    raise ValueError(arm)


def _linear_probe_acc(z_tr: torch.Tensor, y_tr: torch.Tensor, z_te: torch.Tensor, y_te: torch.Tensor) -> float:
    mu = z_tr.mean(dim=0, keepdim=True)
    zc_tr, zc_te = z_tr - mu, z_te - mu
    y_oh = F.one_hot(y_tr, num_classes=4).float()
    yc = y_oh - y_oh.mean(dim=0, keepdim=True)
    d = zc_tr.shape[-1]
    w = torch.linalg.solve(zc_tr.t() @ zc_tr + 10.0 * torch.eye(d), zc_tr.t() @ yc)
    return float(((zc_te @ w + y_oh.mean(dim=0, keepdim=True)).argmax(dim=-1) == y_te).float().mean().item())


def _per_doc_rank1_hit(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    sim = F.normalize(preds.detach().float(), dim=-1) @ F.normalize(targets.detach().float(), dim=-1).t()
    return (sim.argmax(dim=-1) == torch.arange(sim.shape[0], device=sim.device)).float()


def run_arm_seed(
    arm: str,
    h_tr: List[torch.Tensor],
    h_va: List[torch.Tensor],
    h_te: List[torch.Tensor],
    t_tr: torch.Tensor,
    t_va: torch.Tensor,
    t_te: torch.Tensor,
    y_tr: torch.Tensor,
    y_te: torch.Tensor,
    dims: List[int],
    seed: int,
    device: str,
) -> Dict:
    torch.manual_seed(seed)
    aligner = _build_aligner(arm, dims).to(device)
    n_trainable = exact_param_count(aligner, trainable_only=True)

    htr = [x.unsqueeze(1).to(device) for x in h_tr]
    hva = [x.unsqueeze(1).to(device) for x in h_va]
    hte = [x.unsqueeze(1).to(device) for x in h_te]
    ttr = t_tr.to(device)
    tva = t_va.to(device)
    tte = t_te.to(device)

    if arm == "shuffled_pair_mix_n1":
        perm = torch.randperm(ttr.shape[0], generator=torch.Generator().manual_seed(seed + 777)).to(device)
        ttr_fit = ttr[perm]
    else:
        ttr_fit = ttr

    if n_trainable > 0:
        opt = torch.optim.AdamW([p for p in aligner.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
        best_score = (-1.0, -2.0)
        best_state = None
        for step in range(STEPS):
            aligner.train()
            opt.zero_grad(set_to_none=True)
            pred = F.normalize(aligner(htr).squeeze(1), dim=-1)
            cos_loss = (1.0 - (pred * ttr_fit).sum(dim=-1)).mean()
            logits_c = (pred @ ttr_fit.t()) / 0.15
            ce_c = F.cross_entropy(logits_c, torch.arange(pred.shape[0], device=device))
            loss = cos_loss + 0.10 * ce_c
            loss.backward()
            opt.step()

            if step % 10 == 0 or step == STEPS - 1:
                aligner.eval()
                with torch.no_grad():
                    pv = F.normalize(aligner(hva).squeeze(1), dim=-1)
                    va_r1 = retrieval_recall_at_k(pv, tva, k=1)
                    va_cos = float((pv * tva).sum(dim=-1).mean().item())
                    score = (va_r1, va_cos)
                    if score > best_score:
                        best_score = score
                        best_state = {k: v.detach().cpu().clone() for k, v in aligner.state_dict().items()}
        if best_state is not None:
            aligner.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    aligner.eval()
    with torch.no_grad():
        p_tr = F.normalize(aligner(htr).squeeze(1), dim=-1).cpu()
        p_te = F.normalize(aligner(hte).squeeze(1), dim=-1).cpu()
    t_te_cpu = t_te.cpu()

    cos_vec = (p_te * t_te_cpu).sum(dim=-1)
    r1_vec = _per_doc_rank1_hit(p_te, t_te_cpu)
    return {
        "seed": seed,
        "trainable_params": n_trainable,
        "recall_at_1": float(r1_vec.mean().item()),
        "recall_at_5": retrieval_recall_at_k(p_te, t_te_cpu, k=5),
        "unit_cosine": float(cos_vec.mean().item()),
        "centered_cka": centered_cka(p_te, t_te_cpu),
        "topic_probe_acc": _linear_probe_acc(p_tr, y_tr, p_te, y_te),
        "_cos_vec": cos_vec,
        "_r1_vec": r1_vec,
    }


def main() -> None:
    print("=" * 78)
    print("V90.0 — 检索 Recall@K / 单位球余弦主判据下的等容量内容级语义对齐验证")
    print("=" * 78)
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(f"缺少 v88 特征缓存: {BUNDLE_PATH}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    n_docs = int(bundle["labels"].shape[0])
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(n_docs, 0.50, 0.20, seed=42)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)

    raw_inputs = [bundle["h_bert"], bundle["h_tiny"], bundle["h_qwen"]]
    dims = [int(x.shape[-1]) for x in raw_inputs]
    h_tr, h_va, h_te = [], [], []
    for x in raw_inputs:
        mu = x[tr_idx].mean(dim=0, keepdim=True)
        rms = (x[tr_idx] - mu).pow(2).mean().sqrt().clamp(min=1e-6)
        h_tr.append((x[tr_idx] - mu) / rms)
        h_va.append((x[va_idx] - mu) / rms)
        h_te.append((x[te_idx] - mu) / rms)

    tgt_raw = bundle["h_target_raw"]
    t_mu = tgt_raw[tr_idx].mean(dim=0, keepdim=True)
    _, _, vh_t = torch.linalg.svd(tgt_raw[tr_idx] - t_mu, full_matrices=False)
    basis_t = vh_t[:D_SHARED].t().contiguous()
    t_tr = F.normalize((tgt_raw[tr_idx] - t_mu) @ basis_t, dim=-1)
    t_va = F.normalize((tgt_raw[va_idx] - t_mu) @ basis_t, dim=-1)
    t_te = F.normalize((tgt_raw[te_idx] - t_mu) @ basis_t, dim=-1)

    y_tr, y_te = bundle["labels"][tr_idx], bundle["labels"][te_idx]
    centroid_cos = unit_centroid_cosine(t_tr, t_te)
    random_r1 = 1.0 / len(te_idx)
    print(f"划分: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)} | 零参单位质心余弦={centroid_cos:.4f} | 随机 R@1={random_r1:.4f}")

    arms = ["linear_frozen", "mean", "attn", "mix_n1", "mix_n4", "shuffled_pair_mix_n1"]
    results: Dict[str, List[Dict]] = {a: [] for a in arms}
    cos_vecs: Dict[str, List[torch.Tensor]] = {a: [] for a in arms}
    r1_vecs: Dict[str, List[torch.Tensor]] = {a: [] for a in arms}

    for arm in arms:
        for s in SEEDS:
            r = run_arm_seed(arm, h_tr, h_va, h_te, t_tr, t_va, t_te, y_tr, y_te, dims, s, device)
            cos_vecs[arm].append(r.pop("_cos_vec"))
            r1_vecs[arm].append(r.pop("_r1_vec"))
            results[arm].append(r)

    print("\n" + f"{'arm':>22} | {'params':>9} | {'R@1':>6} | {'R@5':>6} | {'Cos':>7} | {'CKA':>6} | {'Probe':>6}")
    print("-" * 78)
    summary = {}
    for arm in arms:
        rs = results[arm]
        obj = {
            "trainable_params": rs[0]["trainable_params"],
            "r1_median": statistics.median([x["recall_at_1"] for x in rs]),
            "r5_median": statistics.median([x["recall_at_5"] for x in rs]),
            "cos_median": statistics.median([x["unit_cosine"] for x in rs]),
            "cka_median": statistics.median([x["centered_cka"] for x in rs]),
            "probe_acc_median": statistics.median([x["topic_probe_acc"] for x in rs]),
        }
        summary[arm] = obj
        print(
            f"{arm:>22} | {obj['trainable_params']:>9,d} | {obj['r1_median']:>6.3f} | {obj['r5_median']:>6.3f} | "
            f"{obj['cos_median']:>7.4f} | {obj['cka_median']:>6.4f} | {obj['probe_acc_median']:>6.3f}"
        )

    assert summary["attn"]["trainable_params"] == summary["mix_n1"]["trainable_params"] == 769792

    # 5-seed 逐文档平均配对检验
    avg_cos_attn = torch.stack(cos_vecs["attn"]).mean(0).numpy()
    avg_cos_mix1 = torch.stack(cos_vecs["mix_n1"]).mean(0).numpy()
    avg_cos_mean = torch.stack(cos_vecs["mean"]).mean(0).numpy()
    avg_cos_shuf = torch.stack(cos_vecs["shuffled_pair_mix_n1"]).mean(0).numpy()
    avg_r1_attn = torch.stack(r1_vecs["attn"]).mean(0).numpy()
    avg_r1_mix1 = torch.stack(r1_vecs["mix_n1"]).mean(0).numpy()
    avg_r1_mean = torch.stack(r1_vecs["mean"]).mean(0).numpy()

    ci_cos_attn_vs_mix1 = paired_bootstrap_ci(avg_cos_attn, avg_cos_mix1, n_boot=2000, seed=42, higher_is_better=True)
    ci_r1_attn_vs_mix1 = paired_bootstrap_ci(avg_r1_attn, avg_r1_mix1, n_boot=2000, seed=43, higher_is_better=True)
    ci_cos_mean_vs_mix1 = paired_bootstrap_ci(avg_cos_mean, avg_cos_mix1, n_boot=2000, seed=44, higher_is_better=True)
    ci_r1_mean_vs_mix1 = paired_bootstrap_ci(avg_r1_mean, avg_r1_mix1, n_boot=2000, seed=45, higher_is_better=True)
    ci_cos_attn_vs_shuf = paired_bootstrap_ci(avg_cos_attn, avg_cos_shuf, n_boot=2000, seed=46, higher_is_better=True)

    attn_wins_cos = sum(1 for i in range(len(SEEDS)) if results["attn"][i]["unit_cosine"] > results["mix_n1"][i]["unit_cosine"])
    mean_wins_cos = sum(1 for i in range(len(SEEDS)) if results["mean"][i]["unit_cosine"] > results["mix_n1"][i]["unit_cosine"])

    c1_beats_controls = (
        summary["attn"]["r1_median"] >= 0.50
        and summary["mean"]["r1_median"] >= 0.50
        and summary["attn"]["unit_cosine" if "unit_cosine" in summary["attn"] else "cos_median"] > centroid_cos + 0.30
        and ci_cos_attn_vs_shuf["ci_low"] > 0.0
    )
    c2_attn_beats_mix1 = attn_wins_cos >= 4 and ci_cos_attn_vs_mix1["ci_low"] > 0.0 and ci_r1_attn_vs_mix1["ci_low"] > 0.0
    c3_mean_beats_mix1 = mean_wins_cos >= 4 and ci_cos_mean_vs_mix1["ci_low"] > 0.0

    if c1_beats_controls and c2_attn_beats_mix1 and c3_mean_beats_mix1:
        verdict = "RETRIEVAL_PROTOCOL_ATTN_AND_MEAN_BEAT_MIX_N1"
    elif c1_beats_controls and c2_attn_beats_mix1:
        verdict = "RETRIEVAL_PROTOCOL_ATTN_BEATS_MIX_N1"
    elif c1_beats_controls:
        verdict = "RETRIEVAL_PROTOCOL_VALID_NO_CLEAR_WINNER"
    else:
        verdict = "RETRIEVAL_PROTOCOL_FAIL"

    print(f"\n等容量 (769,792≡769,792) attn 胜 mix_n1: {attn_wins_cos}/5 | Δcos CI [{ci_cos_attn_vs_mix1['ci_low']:+.4f}, {ci_cos_attn_vs_mix1['ci_high']:+.4f}] | ΔR@1 CI [{ci_r1_attn_vs_mix1['ci_low']:+.4f}, {ci_r1_attn_vs_mix1['ci_high']:+.4f}]")
    print(f"半参 mean (375,552) 胜 mix_n1: {mean_wins_cos}/5 | Δcos CI [{ci_cos_mean_vs_mix1['ci_low']:+.4f}, {ci_cos_mean_vs_mix1['ci_high']:+.4f}] | ΔR@1 CI [{ci_r1_mean_vs_mix1['ci_low']:+.4f}, {ci_r1_mean_vs_mix1['ci_high']:+.4f}]")
    print(f"裁决: {verdict}")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "90.0",
        "slug": "v90_aligner_retrieval_protocol",
        "script_sha256": sha,
        "verdict": verdict,
        "split": split_info,
        "protocol": {
            "primary_metrics": ["recall_at_1 (192-way unseen docs)", "unit_sphere_cosine"],
            "selection_criterion": "val recall_at_1 (tie-break: val unit_sphere_cosine)",
            "loss": "cosine_loss + 0.10 * InfoNCE (tau=0.15)",
            "capacity_matched_pair": {"attn": 769792, "mix_n1": 769792},
            "unit_centroid_baseline_cos": centroid_cos,
            "random_r1": random_r1,
            "seeds": list(SEEDS),
            "steps": STEPS,
        },
        "summary": summary,
        "paired_checks": {
            "attn_beats_mix_n1_cos_wins_of_5": attn_wins_cos,
            "mean_beats_mix_n1_cos_wins_of_5": mean_wins_cos,
            "attn_minus_mix1_cos_ci_5s": ci_cos_attn_vs_mix1,
            "attn_minus_mix1_r1_ci_5s": ci_r1_attn_vs_mix1,
            "mean_minus_mix1_cos_ci_5s": ci_cos_mean_vs_mix1,
            "mean_minus_mix1_r1_ci_5s": ci_r1_mean_vs_mix1,
            "attn_minus_shuffle_cos_ci_5s": ci_cos_attn_vs_shuf,
            "c1_beats_controls": c1_beats_controls,
            "c2_attn_beats_mix1": c2_attn_beats_mix1,
            "c3_mean_beats_mix1": c3_mean_beats_mix1,
        },
        "arms": {a: results[a] for a in arms},
    }
    res_dir = SRC_ROOT / "research" / "aligner" / "v90_aligner_retrieval_protocol" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"写入: {dst}")


if __name__ == "__main__":
    main()
