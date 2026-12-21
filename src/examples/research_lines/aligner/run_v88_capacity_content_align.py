"""V88.0 — 等容量 + 内容级留出的跨架构语义对齐验证。

修复 v86/SPEC.md §5 显式声明的全部四条边界:
  1. 目标不再是 `mean_m Q_m h_m` 的输入投影均值，而是**第 4 个完全独立的语义编码器**
     (`sentence-transformers/all-MiniLM-L6-v2`, 384d → 训练集 PCA-256 单位球语义表征)；
  2. 内容级留出: 640 篇真实 AG_News 新闻文档 (`SplitGuard`: 320 train / 128 val / 192 test)，
     零文档重叠、零噪声克隆；
  3. 严格等容量对 (`BERT-L4` 256d + `TinyBERT-4L` 312d + `Qwen2.5-0.5B` 896d → `d_shared=256`):
     `CrossArchAttnAligner` (769,792) ≡ `MixtureAligner(n=1)` (769,792)，逐参数严格相等；
  4. 多指标联合判定语义对齐 + 泛化 (不只是表征拟合 MSE):
     - held-out 跨文档语义检索 Recall@1 / Recall@5 (192 选 1，随机 0.52% / 2.60%)
     - held-out 中心化 CKA (相对独立 MiniLM 语义几何)
     - held-out MSE vs 训练集均值常值地板
     - 4 类 AG_News 主题线性探针准确率 (仅在 train 对齐表征拟合, test 单次报告)
     - 阴性对照: 训练集标签/文档错配 (`shuffled_pair_mix_n1`)
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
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
    constant_predictor_mse,
    exact_param_count,
    retrieval_recall_at_k,
)

CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
AGNEWS_640_PATH = CACHE_DIR / "agnews_640.json"
BUNDLE_PATH = CACHE_DIR / "v88_real_3backbone_minilm_agnews640.pt"
HUB = Path.home() / ".cache" / "huggingface" / "hub"

D_SHARED = 256
SEEDS = (0, 1, 2, 3, 4)
STEPS = 220
LR = 1.5e-3
WEIGHT_DECAY = 1e-2


def _latest_snapshot(repo_folder: str) -> Path:
    snaps = sorted((HUB / repo_folder / "snapshots").iterdir())
    if not snaps:
        raise FileNotFoundError(f"未找到本地快照: {HUB / repo_folder}")
    valid = [s for s in snaps if (s / "config.json").exists() and ((s / "tokenizer.json").exists() or (s / "vocab.txt").exists())]
    if valid:
        return valid[-1]
    with_cfg = [s for s in snaps if (s / "config.json").exists()]
    if with_cfg:
        return with_cfg[-1]
    return snaps[-1]


def _encode_mean(model_dir: Path, texts: List[str], device: str, max_len: int = 64, bs: int = 64) -> torch.Tensor:
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = transformers.AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
    outs: List[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            res = mod(**enc)
            h = res.last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            outs.append(pooled.cpu())
    del mod
    if device == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(outs, dim=0).contiguous()


def load_or_extract_bundle() -> Dict[str, torch.Tensor]:
    if BUNDLE_PATH.exists():
        return torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    if not AGNEWS_640_PATH.exists():
        raise FileNotFoundError(f"缺少语料缓存: {AGNEWS_640_PATH}")
    data = json.loads(AGNEWS_640_PATH.read_text(encoding="utf-8"))
    texts = [x["text"] for x in data]
    labels = torch.tensor([int(x["label"]) for x in data], dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备 {device} 从本地 HF 快照提取 3 异构输入 + 独立 MiniLM 语义目标 (640 篇真实 AG_News)...")
    h_bert = _encode_mean(CACHE_DIR / "models" / "BERT", texts, device)
    h_tiny = _encode_mean(_latest_snapshot("models--huawei-noah--TinyBERT_General_4L_312D"), texts, device)
    h_qwen = _encode_mean(CACHE_DIR / "models" / "Qwen", texts, device)
    h_target_raw = _encode_mean(_latest_snapshot("models--sentence-transformers--all-MiniLM-L6-v2"), texts, device)

    # 验证 MiniLM 目标与三个输入维度的合理性
    bundle = {
        "h_bert": h_bert,        # [640, 256]
        "h_tiny": h_tiny,        # [640, 312]
        "h_qwen": h_qwen,        # [640, 896]
        "h_target_raw": h_target_raw,  # [640, 384]
        "labels": labels,
    }
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, BUNDLE_PATH)
    return bundle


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
    """在对齐表征 z_tr 上拟合岭回归 4 类探针, 在未见 z_te 上报告准确率。"""
    mu = z_tr.mean(dim=0, keepdim=True)
    zc_tr = z_tr - mu
    zc_te = z_te - mu
    y_oh = F.one_hot(y_tr, num_classes=4).float()
    yc = y_oh - y_oh.mean(dim=0, keepdim=True)
    d = zc_tr.shape[-1]
    w = torch.linalg.solve(zc_tr.t() @ zc_tr + 10.0 * torch.eye(d), zc_tr.t() @ yc)
    logits = zc_te @ w + y_oh.mean(dim=0, keepdim=True)
    return float((logits.argmax(dim=-1) == y_te).float().mean().item())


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
    n_total = exact_param_count(aligner, trainable_only=False)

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
        best_va = float("inf")
        best_state = None
        for _ in range(STEPS):
            aligner.train()
            opt.zero_grad(set_to_none=True)
            pred = F.normalize(aligner(htr).squeeze(1), dim=-1)
            # 联合语义对齐损失: 单位球 MSE (≈ 2*(1-cos)) + 温和 InfoNCE 对比项
            mse = F.mse_loss(pred, ttr_fit)
            logits_c = (pred @ ttr_fit.t()) / 0.15
            ce_c = F.cross_entropy(logits_c, torch.arange(pred.shape[0], device=device))
            loss = mse + 0.05 * ce_c
            loss.backward()
            opt.step()

            if _ % 10 == 0 or _ == STEPS - 1:
                aligner.eval()
                with torch.no_grad():
                    pv = F.normalize(aligner(hva).squeeze(1), dim=-1)
                    va_mse = float(F.mse_loss(pv, tva).item())
                    if va_mse < best_va:
                        best_va = va_mse
                        best_state = {k: v.detach().cpu().clone() for k, v in aligner.state_dict().items()}
        if best_state is not None:
            aligner.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    aligner.eval()
    with torch.no_grad():
        p_tr = F.normalize(aligner(htr).squeeze(1), dim=-1).cpu()
        p_te = F.normalize(aligner(hte).squeeze(1), dim=-1).cpu()
    t_te_cpu = t_te.cpu()

    mse_te = float(F.mse_loss(p_te, t_te_cpu).item())
    cos_per_doc = (p_te * t_te_cpu).sum(dim=-1)
    cos_mean = float(cos_per_doc.mean().item())
    r1 = retrieval_recall_at_k(p_te, t_te_cpu, k=1)
    r5 = retrieval_recall_at_k(p_te, t_te_cpu, k=5)
    cka = centered_cka(p_te, t_te_cpu)
    probe_acc = _linear_probe_acc(p_tr, y_tr, p_te, y_te)
    return {
        "seed": seed,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "heldout_mse": mse_te,
        "heldout_cos": cos_mean,
        "recall_at_1": r1,
        "recall_at_5": r5,
        "centered_cka": cka,
        "topic_probe_acc": probe_acc,
        "_per_doc_cos": cos_per_doc,
        "_per_doc_mse": ((p_te - t_te_cpu) ** 2).mean(dim=-1),
    }


def main() -> None:
    print("=" * 78)
    print("V88.0 — 等容量 + 内容级留出的跨架构语义对齐验证 (独立 MiniLM 语义目标)")
    print("=" * 78)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_or_extract_bundle()
    n_docs = int(bundle["labels"].shape[0])
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(n_docs, 0.50, 0.20, seed=42)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)

    raw_inputs = [bundle["h_bert"], bundle["h_tiny"], bundle["h_qwen"]]
    dims = [int(x.shape[-1]) for x in raw_inputs]

    # 严格只在训练集统计均值与 RMS 进行归一化 (避免 Qwen Massive Activation 淹没)
    h_tr, h_va, h_te = [], [], []
    for x in raw_inputs:
        mu = x[tr_idx].mean(dim=0, keepdim=True)
        rms = (x[tr_idx] - mu).pow(2).mean().sqrt().clamp(min=1e-6)
        h_tr.append((x[tr_idx] - mu) / rms)
        h_va.append((x[va_idx] - mu) / rms)
        h_te.append((x[te_idx] - mu) / rms)

    # 独立第 4 模型 all-MiniLM-L6-v2 语义目标: 仅在训练集拟合中心化 + PCA-256 + 单位球归一化
    tgt_raw = bundle["h_target_raw"]
    t_mu = tgt_raw[tr_idx].mean(dim=0, keepdim=True)
    _, _, vh_t = torch.linalg.svd(tgt_raw[tr_idx] - t_mu, full_matrices=False)
    basis_t = vh_t[:D_SHARED].t().contiguous()
    t_tr = F.normalize((tgt_raw[tr_idx] - t_mu) @ basis_t, dim=-1)
    t_va = F.normalize((tgt_raw[va_idx] - t_mu) @ basis_t, dim=-1)
    t_te = F.normalize((tgt_raw[te_idx] - t_mu) @ basis_t, dim=-1)

    y_tr = bundle["labels"][tr_idx]
    y_te = bundle["labels"][te_idx]

    floor_mse = constant_predictor_mse(t_tr, t_te)
    print(f"文档划分: train={len(tr_idx)} / val={len(va_idx)} / test={len(te_idx)} (内容级零重叠)")
    print(f"输入底座维度: {dims} -> d_shared={D_SHARED}; 常值地板 MSE={floor_mse:.6f}; 随机 R@1={1/len(te_idx):.4f}")

    arms = ["linear_frozen", "mean", "attn", "mix_n1", "mix_n4", "shuffled_pair_mix_n1"]
    results: Dict[str, List[Dict]] = {a: [] for a in arms}
    per_doc_cos: Dict[str, List[torch.Tensor]] = {a: [] for a in arms}
    per_doc_mse: Dict[str, List[torch.Tensor]] = {a: [] for a in arms}

    for arm in arms:
        for s in SEEDS:
            r = run_arm_seed(arm, h_tr, h_va, h_te, t_tr, t_va, t_te, y_tr, y_te, dims, s, device)
            per_doc_cos[arm].append(r.pop("_per_doc_cos"))
            per_doc_mse[arm].append(r.pop("_per_doc_mse"))
            results[arm].append(r)

    print("\n" + f"{'arm':>22} | {'params':>9} | {'MSE':>8} | {'Cos':>7} | {'R@1':>6} | {'R@5':>6} | {'CKA':>6} | {'Probe':>6}")
    print("-" * 88)
    summary = {}
    for arm in arms:
        rs = results[arm]
        s_obj = {
            "trainable_params": rs[0]["trainable_params"],
            "total_params": rs[0]["total_params"],
            "mse_median": statistics.median([x["heldout_mse"] for x in rs]),
            "cos_median": statistics.median([x["heldout_cos"] for x in rs]),
            "r1_median": statistics.median([x["recall_at_1"] for x in rs]),
            "r5_median": statistics.median([x["recall_at_5"] for x in rs]),
            "cka_median": statistics.median([x["centered_cka"] for x in rs]),
            "probe_acc_median": statistics.median([x["topic_probe_acc"] for x in rs]),
        }
        summary[arm] = s_obj
        print(
            f"{arm:>22} | {s_obj['trainable_params']:>9,d} | {s_obj['mse_median']:>8.5f} | "
            f"{s_obj['cos_median']:>7.4f} | {s_obj['r1_median']:>6.3f} | {s_obj['r5_median']:>6.3f} | "
            f"{s_obj['cka_median']:>6.4f} | {s_obj['probe_acc_median']:>6.3f}"
        )

    # 精确等容量对检验: mix_n1 vs attn (769,792 == 769,792)
    assert summary["attn"]["trainable_params"] == summary["mix_n1"]["trainable_params"]
    paired_cos_wins = sum(
        1 for i in range(len(SEEDS)) if results["mix_n1"][i]["heldout_cos"] > results["attn"][i]["heldout_cos"]
    )
    paired_mse_wins = sum(
        1 for i in range(len(SEEDS)) if results["mix_n1"][i]["heldout_mse"] < results["attn"][i]["heldout_mse"]
    )
    cos_ci_s0 = paired_bootstrap_ci(per_doc_cos["mix_n1"][0].numpy(), per_doc_cos["attn"][0].numpy(), n_boot=2000, seed=42, higher_is_better=True)
    mse_ci_s0 = paired_bootstrap_ci(per_doc_mse["mix_n1"][0].numpy(), per_doc_mse["attn"][0].numpy(), n_boot=2000, seed=42, higher_is_better=False)
    cos_ci_vs_shuf = paired_bootstrap_ci(per_doc_cos["mix_n1"][0].numpy(), per_doc_cos["shuffled_pair_mix_n1"][0].numpy(), n_boot=2000, seed=142, higher_is_better=True)

    # 汇总平均 5 seed 逐文档对比 (更低方差)
    avg_mix_cos = torch.stack(per_doc_cos["mix_n1"]).mean(0).numpy()
    avg_attn_cos = torch.stack(per_doc_cos["attn"]).mean(0).numpy()
    avg_mix_mse = torch.stack(per_doc_mse["mix_n1"]).mean(0).numpy()
    avg_attn_mse = torch.stack(per_doc_mse["attn"]).mean(0).numpy()
    cos_ci_5s = paired_bootstrap_ci(avg_mix_cos, avg_attn_cos, n_boot=2000, seed=242, higher_is_better=True)
    mse_ci_5s = paired_bootstrap_ci(avg_mix_mse, avg_attn_mse, n_boot=2000, seed=342, higher_is_better=False)

    beats_floor = all(summary[a]["mse_median"] < floor_mse for a in ("mean", "attn", "mix_n1", "mix_n4"))
    beats_shuffle = summary["mix_n1"]["r1_median"] > summary["shuffled_pair_mix_n1"]["r1_median"] + 0.1 and cos_ci_vs_shuf["ci_low"] > 0
    mix_beats_attn = paired_cos_wins >= 4 and cos_ci_5s["ci_low"] > 0
    attn_beats_mix = (len(SEEDS) - paired_cos_wins) >= 4 and cos_ci_5s["ci_high"] < 0
    ladder_strict = summary["mix_n4"]["mse_median"] < summary["attn"]["mse_median"] < summary["mean"]["mse_median"] < floor_mse < summary["linear_frozen"]["mse_median"]

    if beats_floor and beats_shuffle and mix_beats_attn:
        verdict = "CAPACITY_MATCHED_MIX_WINS"
    elif beats_floor and beats_shuffle and attn_beats_mix:
        verdict = "CAPACITY_MATCHED_ATTN_WINS"
    elif beats_floor and beats_shuffle:
        verdict = "CAPACITY_MATCHED_NO_CLEAR_WINNER"
    else:
        verdict = "SEMANTIC_ALIGN_FAIL"

    print(f"\n等容量对 (769,792 ≡ 769,792): mix_n1 vs attn cos wins = {paired_cos_wins}/5, mse wins = {paired_mse_wins}/5")
    print(f"  5-seed 逐文档配对 Δcos 95% CI = [{cos_ci_5s['ci_low']:+.5f}, {cos_ci_5s['ci_high']:+.5f}]")
    print(f"  5-seed 逐文档配对 Δmse(attn-mix) 95% CI = [{mse_ci_5s['ci_low']:+.6f}, {mse_ci_5s['ci_high']:+.6f}]")
    print(f"裁决: {verdict} | beats_floor={beats_floor} | beats_shuffle={beats_shuffle} | ladder_strict={ladder_strict}")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "88.0",
        "slug": "v88_capacity_content_align",
        "script_sha256": sha,
        "verdict": verdict,
        "split": split_info,
        "protocol": {
            "inputs": ["google/bert_uncased_L-4_H-256_A-4 (256d)", "huawei-noah/TinyBERT_General_4L_312D (312d)", "Qwen/Qwen2.5-0.5B-Instruct (896d)"],
            "independent_target": "sentence-transformers/all-MiniLM-L6-v2 (384d -> train-fit PCA-256 unit sphere)",
            "dataset": "AG_News 640 balanced (160/class), content-level zero-overlap 320/128/192",
            "capacity_matched_pair": {"attn": summary["attn"]["trainable_params"], "mix_n1": summary["mix_n1"]["trainable_params"]},
            "steps": STEPS,
            "seeds": list(SEEDS),
            "loss": "unit-sphere MSE + 0.05 * InfoNCE (tau=0.15), val-MSE early checkpoint selection",
        },
        "constant_floor_mse": floor_mse,
        "summary": summary,
        "paired_checks": {
            "mix_n1_vs_attn_cos_wins_of_5": paired_cos_wins,
            "mix_n1_vs_attn_mse_wins_of_5": paired_mse_wins,
            "seed0_cos_ci_mix_minus_attn": cos_ci_s0,
            "seed0_mse_ci_attn_minus_mix": mse_ci_s0,
            "five_seed_doc_cos_ci_mix_minus_attn": cos_ci_5s,
            "five_seed_doc_mse_ci_attn_minus_mix": mse_ci_5s,
            "seed0_cos_ci_mix_minus_shuffle": cos_ci_vs_shuf,
            "beats_floor": beats_floor,
            "beats_shuffle": beats_shuffle,
            "ladder_strict": ladder_strict,
        },
        "arms": {a: results[a] for a in arms},
    }
    res_dir = SRC_ROOT / "research" / "aligner" / "v88_capacity_content_align" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"写入: {dst}")


if __name__ == "__main__":
    main()
