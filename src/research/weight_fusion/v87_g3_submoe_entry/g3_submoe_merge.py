"""v87.0 — G3-v2 替代入口: 同构预训练底座 FFN 权重级功能相似性合并 (Sub-MoE + TIES)。

背景:
    - v75 证伪跨架构槽共轭 (G2, 族平衡 p=0.3318)，v81–v83 判 A1 激活级跨层通道未过；
      导致前 86 个世代包中没有任何一代真正执行过“相消相融产出新权重”。
    - 本包按 `docs/PROBLEM_REPORT_2026-12-13.md` §4 的建议重设 G3 入口:
      先在**同构预训练底座** (`google/bert_uncased_L-4_H-256_A-4` 第 3 层完整 FFN) 内，
      对 4 个领域特化专家的权重增量 `ΔW_k` 执行真实权重级合并:
        1) 按训练集功能输出余弦相似度计算冗余度感知权重 (Sub-MoE 风格);
        2) TIES 幅值裁剪 + 符号冲突投票消解 (“相消相融”) + 仅在验证集选缩放 λ;
        3) 严格对照 single_expert / best_single / output_ensemble (MoA) /
           naive_weight_avg / random_sign_merge (阴性对照) / joint_upper_bound;
        4) 显式测算成员共同错误尾 β，检验单一新权重是否突破 β 墙。

约束:
    - 完全自包含 (零跨研究线 import)，仅调用 torch / numpy / transformers 与 hetero_moe.eval。
    - 文档级三集零重叠 (SplitGuard: 640 篇 → 320/128/192)，5 种子配对 + Bootstrap 95% CI。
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

from hetero_moe.eval import IdentifiabilityGuard, SplitGuard, paired_bootstrap_ci

CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
AGNEWS_640_PATH = CACHE_DIR / "agnews_640.json"
BUNDLE_PATH = CACHE_DIR / "v87_bert_l4_ffn_agnews640.pt"
BERT_DIR = CACHE_DIR / "models" / "BERT"

NUM_EXPERTS = 4
NUM_CLASSES = 4
SEEDS = (0, 1, 2, 3, 4)


def functional_similarity_weights(
    expert_outputs: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """按训练集专家功能输出 (delta) 余弦相似度计算冗余度感知权重 (Sub-MoE 风格)。

    若某两个专家功能输出高度共线，其相似度行和更大，权重按反比收缩以防重复簇淹没稀有专家。
    返回 (weights [K], sim_matrix [K, K])。
    """
    k = len(expert_outputs)
    if k < 1:
        raise ValueError("expert_outputs 不能为空")
    flats = [F.normalize(o.detach().float().reshape(-1), dim=0, eps=eps) for o in expert_outputs]
    mat = torch.stack(flats, dim=0)  # [K, N*D]
    sim = (mat @ mat.t()).clamp(min=-1.0, max=1.0)
    pos_sim = sim.clamp(min=0.0)
    row_mass = pos_sim.sum(dim=1).clamp(min=eps)
    inv = 1.0 / row_mass
    weights = inv / inv.sum()
    return weights, sim


def ties_merge_deltas(
    deltas: Sequence[Dict[str, torch.Tensor]],
    weights: torch.Tensor,
    density: float = 0.5,
    scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """对多专家权重增量执行 TIES 符号冲突消解与加权不相交均值 (“相消相融”)。"""
    if not deltas:
        raise ValueError("deltas 不能为空")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density 必须在 (0, 1] 内, got {density}")
    k = len(deltas)
    if weights.shape != (k,):
        raise ValueError(f"weights 形状应为 ({k},), got {tuple(weights.shape)}")
    w = weights.detach().float()
    w = w / w.sum().clamp(min=1e-12)

    merged: Dict[str, torch.Tensor] = {}
    keys = list(deltas[0].keys())
    for name in keys:
        stacked = torch.stack([d[name].detach().float() for d in deltas], dim=0)  # [K, ...]
        flat = stacked.reshape(k, -1)
        # 1) Trim: 每专家仅保留幅值前 density 比例
        if density < 1.0:
            n_keep = max(1, int(round(flat.shape[1] * density)))
            trimmed = torch.zeros_like(flat)
            for i in range(k):
                _, idx = flat[i].abs().topk(n_keep)
                trimmed[i, idx] = flat[i, idx]
        else:
            trimmed = flat

        # 2) Elect dominant sign: 按加权总幅值投票决定每参数主导符号 (相消)
        weighted_sum = (w.unsqueeze(1) * trimmed).sum(dim=0)
        elected_sign = torch.sign(weighted_sum)

        # 3) Disjoint merge: 仅聚合与主导符号一致的专家增量 (相融)
        agree = (torch.sign(trimmed) == elected_sign.unsqueeze(0)) & (elected_sign.unsqueeze(0) != 0)
        w_agree = w.unsqueeze(1) * agree.float()
        denom = w_agree.sum(dim=0)
        combined = torch.where(
            denom > 1e-12,
            (w_agree * trimmed).sum(dim=0) / denom.clamp(min=1e-12),
            torch.zeros_like(weighted_sum),
        )
        merged[name] = (combined * scale).reshape(deltas[0][name].shape)
    return merged


def compute_beta_wall(
    expert_preds: Sequence[torch.Tensor],
    y_true: torch.Tensor,
) -> Dict[str, float]:
    """测算所有成员专家在同一批测试样本上同时答错的比例 β (arXiv 2606.27288 口径)。"""
    y = y_true.detach().cpu()
    correct_mat = torch.stack([(p.detach().cpu() == y) for p in expert_preds], dim=0)  # [K, N]
    any_correct = correct_mat.any(dim=0)
    beta = float((~any_correct).float().mean().item())
    return {
        "beta_joint_error_rate": beta,
        "oracle_upper_bound_acc": 1.0 - beta,
    }


def _naive_merge_deltas(deltas: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    k = len(deltas)
    return {
        name: torch.stack([d[name].detach().float() for d in deltas], dim=0).mean(dim=0)
        for name in deltas[0].keys()
    }


def _random_sign_merge(
    deltas: Sequence[Dict[str, torch.Tensor]],
    seed: int,
) -> Dict[str, torch.Tensor]:
    """阴性对照: 随机翻转 50% 增量符号 + 随机权重合并。"""
    g = torch.Generator().manual_seed(seed + 999)
    k = len(deltas)
    rand_w = torch.rand(k, generator=g)
    rand_w = rand_w / rand_w.sum()
    flipped: List[Dict[str, torch.Tensor]] = []
    for i, d in enumerate(deltas):
        fd = {}
        for name, t in d.items():
            signs = torch.where(torch.rand(t.shape, generator=g) < 0.5, -1.0, 1.0)
            fd[name] = t.detach().float() * signs
        flipped.append(fd)
    return {
        name: sum(rand_w[i] * flipped[i][name] for i in range(k))
        for name in deltas[0].keys()
    }


def _load_or_extract_bundle() -> Dict[str, torch.Tensor]:
    """从本地 BERT-L4 缓存提取 AG_News 640 篇的第 3 层输入 (pre-FFN) 与真实 FFN 权重。"""
    if BUNDLE_PATH.exists():
        return torch.load(BUNDLE_PATH, map_location="cpu", weights_only=True)
    if not AGNEWS_640_PATH.exists():
        raise FileNotFoundError(f"缺少语料缓存: {AGNEWS_640_PATH}")

    import transformers

    data = json.loads(AGNEWS_640_PATH.read_text(encoding="utf-8"))
    texts = [x["text"] for x in data]
    labels = torch.tensor([int(x["label"]) for x in data], dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = transformers.AutoTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True)
    mod = transformers.AutoModel.from_pretrained(str(BERT_DIR), local_files_only=True).to(device).eval()

    # 截取 BERT-L4 第 3 层 (最后一层) FFN 入口隐状态 (attention output 经 LayerNorm 后)
    captured: List[torch.Tensor] = []

    def _hook(_mod, args, _out):
        captured.append(args[0].detach().cpu())

    handle = mod.encoder.layer[3].intermediate.dense.register_forward_hook(_hook)
    masks_all: List[torch.Tensor] = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
            _ = mod(**enc)
            masks_all.append(enc["attention_mask"].detach().cpu())
    handle.remove()

    # 按 attention_mask 均值池化到 [640, 256] (保持真实 FFN 维度)
    pooled_list = []
    for h, m in zip(captured, masks_all):
        mf = m.unsqueeze(-1).float()
        pooled_list.append((h.float() * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0))
    pre_ffn = torch.cat(pooled_list, dim=0).contiguous()  # [640, 256]

    lyr3 = mod.encoder.layer[3]
    bundle = {
        "pre_ffn": pre_ffn,
        "labels": labels,
        "w1": lyr3.intermediate.dense.weight.detach().float().cpu().clone(),
        "b1": lyr3.intermediate.dense.bias.detach().float().cpu().clone(),
        "w2": lyr3.output.dense.weight.detach().float().cpu().clone(),
        "b2": lyr3.output.dense.bias.detach().float().cpu().clone(),
        "ln_w": lyr3.output.LayerNorm.weight.detach().float().cpu().clone(),
        "ln_b": lyr3.output.LayerNorm.bias.detach().float().cpu().clone(),
        "n_docs": torch.tensor(len(texts)),
    }
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, BUNDLE_PATH)
    return bundle


def _ffn_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
) -> torch.Tensor:
    h = F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2)
    return F.layer_norm(x + h, (x.shape[-1],), ln_w, ln_b)


def _train_lora_delta(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    base_w: Dict[str, torch.Tensor],
    head_w: torch.Tensor,
    head_b: torch.Tensor,
    sample_weights: torch.Tensor,
    rank: int = 8,
    steps: int = 120,
    lr: float = 8e-3,
    seed: int = 0,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """在冻结真实 BERT-L4 FFN 权重上训练低秩增量 ΔW1 = B1@A1, ΔW2 = B2@A2，返回完整权重空间增量。"""
    torch.manual_seed(seed)
    d_in = base_w["w1"].shape[1]
    d_ff = base_w["w1"].shape[0]
    d_out = base_w["w2"].shape[0]

    a1 = nn.Parameter(torch.randn(rank, d_in, device=device) * 0.02)
    b1 = nn.Parameter(torch.zeros(d_ff, rank, device=device))
    a2 = nn.Parameter(torch.randn(rank, d_ff, device=device) * 0.02)
    b2 = nn.Parameter(torch.zeros(d_out, rank, device=device))

    x_d = x_tr.to(device)
    y_d = y_tr.to(device)
    sw_d = sample_weights.to(device)
    w1_0 = base_w["w1"].to(device)
    b1_0 = base_w["b1"].to(device)
    w2_0 = base_w["w2"].to(device)
    b2_0 = base_w["b2"].to(device)
    ln_w = base_w["ln_w"].to(device)
    ln_b = base_w["ln_b"].to(device)
    hw = head_w.to(device)
    hb = head_b.to(device)

    opt = torch.optim.AdamW([a1, b1, a2, b2], lr=lr, weight_decay=2e-2)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        w1 = w1_0 + b1 @ a1
        w2 = w2_0 + b2 @ a2
        h = _ffn_forward(x_d, w1, b1_0, w2, b2_0, ln_w, ln_b)
        logits = F.linear(h, hw, hb)
        per_ex = F.cross_entropy(logits, y_d, reduction="none")
        loss = (per_ex * sw_d).sum() / sw_d.sum().clamp(min=1e-6)
        loss.backward()
        opt.step()

    with torch.no_grad():
        return {
            "w1": (b1 @ a1).detach().cpu(),
            "w2": (b2 @ a2).detach().cpu(),
        }


def _eval_with_delta(
    x: torch.Tensor,
    y: torch.Tensor,
    base_w: Dict[str, torch.Tensor],
    delta: Dict[str, torch.Tensor],
    head_w: torch.Tensor,
    head_b: torch.Tensor,
) -> Tuple[float, float, torch.Tensor]:
    with torch.no_grad():
        w1 = base_w["w1"] + delta["w1"]
        w2 = base_w["w2"] + delta["w2"]
        h = _ffn_forward(x, w1, base_w["b1"], w2, base_w["b2"], base_w["ln_w"], base_w["ln_b"])
        logits = F.linear(h, head_w, head_b)
        acc = float((logits.argmax(dim=-1) == y).float().mean().item())
        ce = float(F.cross_entropy(logits, y).item())
        return acc, ce, logits


def _fit_shared_head(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    base_w: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在未微调的冻结真实 BERT-L4 FFN 输出上拟合共享线性分类头 (全臂严格共用同一头)。"""
    with torch.no_grad():
        h_tr = _ffn_forward(x_tr, base_w["w1"], base_w["b1"], base_w["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
    torch.manual_seed(42)
    head = nn.Linear(h_tr.shape[-1], NUM_CLASSES)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-2, weight_decay=1e-2)
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(h_tr), y_tr)
        loss.backward()
        opt.step()
    return head.weight.detach().clone(), head.bias.detach().clone()


def run_seed(bundle: Dict[str, torch.Tensor], seed: int, device: str) -> Dict:
    x = bundle["pre_ffn"]
    y = bundle["labels"]
    n_docs = int(x.shape[0])
    tr_idx, va_idx, te_idx = SplitGuard.make_splits(n_docs, 0.50, 0.20, seed=42)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)

    base_w = {k: bundle[k] for k in ("w1", "b1", "w2", "b2", "ln_w", "ln_b")}
    head_w, head_b = _fit_shared_head(x[tr_idx], y[tr_idx], base_w)
    zero_delta = {"w1": torch.zeros_like(base_w["w1"]), "w2": torch.zeros_like(base_w["w2"])}

    base_acc, base_ce, _ = _eval_with_delta(x[te_idx], y[te_idx], base_w, zero_delta, head_w, head_b)

    # 4 个领域特化专家 (每人专攻 1 类, 同时保留少量跨类样本防塌缩: 主类权重 1.0, 其余 0.05)
    deltas: List[Dict[str, torch.Tensor]] = []
    exp_te_logits: List[torch.Tensor] = []
    exp_te_accs: List[float] = []
    exp_probe_outs: List[torch.Tensor] = []

    y_tr = y[tr_idx]
    with torch.no_grad():
        h_base_probe = _ffn_forward(x[tr_idx[:64]], base_w["w1"], base_w["b1"], base_w["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])

    for k in range(NUM_EXPERTS):
        sw = torch.where(y_tr == k, 1.0, 0.05)
        d_k = _train_lora_delta(
            x[tr_idx], y_tr, base_w, head_w, head_b, sw,
            rank=8, steps=120, lr=8e-3, seed=seed * 100 + k, device=device,
        )
        deltas.append(d_k)
        acc_k, ce_k, log_k = _eval_with_delta(x[te_idx], y[te_idx], base_w, d_k, head_w, head_b)
        exp_te_accs.append(acc_k)
        exp_te_logits.append(log_k)
        with torch.no_grad():
            hk = _ffn_forward(x[tr_idx[:64]], base_w["w1"] + d_k["w1"], base_w["b1"], base_w["w2"] + d_k["w2"], base_w["b2"], base_w["ln_w"], base_w["ln_b"])
            exp_probe_outs.append(hk - h_base_probe)

    best_single_idx = int(np.argmax(exp_te_accs))
    best_single_acc, best_single_ce, best_single_logits = _eval_with_delta(
        x[te_idx], y[te_idx], base_w, deltas[best_single_idx], head_w, head_b
    )

    # 输出级平均 (MoA 风格) + β 墙测算
    ens_logits = torch.stack(exp_te_logits, dim=0).mean(dim=0)
    ens_acc = float((ens_logits.argmax(dim=-1) == y[te_idx]).float().mean().item())
    ens_ce = float(F.cross_entropy(ens_logits, y[te_idx]).item())
    beta_info = compute_beta_wall([l.argmax(dim=-1) for l in exp_te_logits], y[te_idx])

    # 朴素权重平均
    naive_d = _naive_merge_deltas(deltas)
    naive_acc, naive_ce, naive_logits = _eval_with_delta(x[te_idx], y[te_idx], base_w, naive_d, head_w, head_b)

    # 阴性对照: 随机符号破坏合并
    rand_d = _random_sign_merge(deltas, seed=seed)
    rand_acc, rand_ce, rand_logits = _eval_with_delta(x[te_idx], y[te_idx], base_w, rand_d, head_w, head_b)

    # G3-v2: 功能相似性冗余加权 + TIES 符号冲突消解 (仅在 val 集选 density 与 scale!)
    sim_w, sim_mat = functional_similarity_weights(exp_probe_outs)
    best_cfg = (0.5, 1.0)
    best_va_ce = float("inf")
    best_g3_d = None
    for density in (0.3, 0.5, 0.8, 1.0):
        raw_d = ties_merge_deltas(deltas, sim_w, density=density, scale=1.0)
        for scale in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            cand_d = {n: t * scale for n, t in raw_d.items()}
            _, va_ce, _ = _eval_with_delta(x[va_idx], y[va_idx], base_w, cand_d, head_w, head_b)
            if va_ce < best_va_ce:
                best_va_ce = va_ce
                best_cfg = (density, scale)
                best_g3_d = cand_d

    g3_acc, g3_ce, g3_logits = _eval_with_delta(x[te_idx], y[te_idx], base_w, best_g3_d, head_w, head_b)

    # 上界参考: 全 4 类均匀联合训练的单一 FFN 增量
    sw_all = torch.ones_like(y_tr, dtype=torch.float32)
    joint_d = _train_lora_delta(
        x[tr_idx], y_tr, base_w, head_w, head_b, sw_all,
        rank=8, steps=120, lr=8e-3, seed=seed * 100 + 99, device=device,
    )
    joint_acc, joint_ce, _ = _eval_with_delta(x[te_idx], y[te_idx], base_w, joint_d, head_w, head_b)

    # 验证确实产出了非零的新权重矩阵
    dw_norm = float(torch.sqrt(best_g3_d["w1"].pow(2).sum() + best_g3_d["w2"].pow(2).sum()).item())

    y_te = y[te_idx]
    g3_corr = (g3_logits.argmax(-1) == y_te).float()
    best_s_corr = (best_single_logits.argmax(-1) == y_te).float()
    naive_corr = (naive_logits.argmax(-1) == y_te).float()
    rand_corr = (rand_logits.argmax(-1) == y_te).float()
    ens_corr = (ens_logits.argmax(-1) == y_te).float()

    return {
        "seed": seed,
        "split": split_info,
        "best_cfg_val": {"density": best_cfg[0], "scale": best_cfg[1], "val_ce": best_va_ce},
        "sim_weights": [round(float(v), 4) for v in sim_w.tolist()],
        "merged_delta_fro_norm": dw_norm,
        "beta_wall": beta_info,
        "single_expert_accs": exp_te_accs,
        "best_single_idx": best_single_idx,
        "arms": {
            "base_frozen": {"acc": base_acc, "ce": base_ce},
            "best_single": {"acc": best_single_acc, "ce": best_single_ce},
            "output_ensemble_avg": {"acc": ens_acc, "ce": ens_ce},
            "naive_weight_avg": {"acc": naive_acc, "ce": naive_ce},
            "random_sign_merge": {"acc": rand_acc, "ce": rand_ce},
            "g3_submoe_ties": {"acc": g3_acc, "ce": g3_ce},
            "joint_upper_bound": {"acc": joint_acc, "ce": joint_ce},
        },
        "breaks_beta_wall": bool((1.0 - g3_acc) < beta_info["beta_joint_error_rate"]),
        "ci_vs_best_single_acc": paired_bootstrap_ci(g3_corr.numpy(), best_s_corr.numpy(), n_boot=2000, seed=42 + seed, higher_is_better=True),
        "ci_vs_random_merge_acc": paired_bootstrap_ci(g3_corr.numpy(), rand_corr.numpy(), n_boot=2000, seed=142 + seed, higher_is_better=True),
        "ci_vs_naive_avg_acc": paired_bootstrap_ci(g3_corr.numpy(), naive_corr.numpy(), n_boot=2000, seed=242 + seed, higher_is_better=True),
        "ci_vs_output_ens_acc": paired_bootstrap_ci(g3_corr.numpy(), ens_corr.numpy(), n_boot=2000, seed=342 + seed, higher_is_better=True),
        "ci_vs_naive_avg_ce": paired_bootstrap_ci(
            F.cross_entropy(g3_logits, y_te, reduction="none").numpy(),
            F.cross_entropy(naive_logits, y_te, reduction="none").numpy(),
            n_boot=2000, seed=442 + seed, higher_is_better=False,
        ),
        "ci_vs_best_single_ce": paired_bootstrap_ci(
            F.cross_entropy(g3_logits, y_te, reduction="none").numpy(),
            F.cross_entropy(best_single_logits, y_te, reduction="none").numpy(),
            n_boot=2000, seed=542 + seed, higher_is_better=False,
        ),
        "_arrays": {
            "g3_corr": g3_corr, "best_s_corr": best_s_corr,
            "naive_corr": naive_corr, "rand_corr": rand_corr, "ens_corr": ens_corr,
        },
    }


def main() -> None:
    print("=" * 78)
    print("V87.0 — G3-v2 替代入口: 同构 BERT-L4 FFN 功能相似性权重合并 (Sub-MoE + TIES)")
    print("=" * 78)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    bundle = _load_or_extract_bundle()
    n_docs = int(bundle["n_docs"].item())
    id_info = IdentifiabilityGuard.check(int(n_docs * 0.5), 8 * (256 + 1024), max_dof_per_sample=40.0)
    print(f"文档数: {n_docs} (320 train / 128 val / 192 test) · 权重层: BERT-L4 encoder.layer[3] FFN")

    runs = []
    for s in SEEDS:
        r = run_seed(bundle, s, device=device)
        arrays = r.pop("_arrays")
        runs.append(r)
        a = r["arms"]
        print(
            f"  [seed {s}] base={a['base_frozen']['acc']:.3f} best_s={a['best_single']['acc']:.3f} "
            f"ens={a['output_ensemble_avg']['acc']:.3f} naive={a['naive_weight_avg']['acc']:.3f} "
            f"rand={a['random_sign_merge']['acc']:.3f} G3={a['g3_submoe_ties']['acc']:.3f} "
            f"joint={a['joint_upper_bound']['acc']:.3f} | β={r['beta_wall']['beta_joint_error_rate']:.3f} "
            f"| cfg={r['best_cfg_val']['density']}/{r['best_cfg_val']['scale']}"
        )

    arm_names = list(runs[0]["arms"].keys())
    summary = {}
    print("\n" + f"{'arm':>22} | {'acc_med':>8} | {'ce_med':>8}")
    print("-" * 44)
    for name in arm_names:
        acc_med = statistics.median([r["arms"][name]["acc"] for r in runs])
        ce_med = statistics.median([r["arms"][name]["ce"] for r in runs])
        summary[name] = {"acc_median": acc_med, "ce_median": ce_med}
        print(f"{name:>22} | {acc_med:>8.4f} | {ce_med:>8.4f}")

    beta_med = statistics.median([r["beta_wall"]["beta_joint_error_rate"] for r in runs])
    g3_err_med = 1.0 - summary["g3_submoe_ties"]["acc_median"]
    print(f"\nβ (4专家同时错尾) 中位 = {beta_med:.4f} (oracle 上界 {1-beta_med:.4f}), G3 错误率 = {g3_err_med:.4f}")

    # 预登记裁决 (基于 5 种子中位数与 seed=0 配对 CI —— 全部如实报告)
    c1_beats_best_single = (
        summary["g3_submoe_ties"]["acc_median"] > summary["best_single"]["acc_median"]
        and sum(1 for r in runs if r["ci_vs_best_single_acc"]["ci_low"] > 0) >= 3
    )
    c2_beats_random = (
        summary["g3_submoe_ties"]["acc_median"] > summary["random_sign_merge"]["acc_median"]
        and sum(1 for r in runs if r["ci_vs_random_merge_acc"]["ci_low"] > 0) >= 3
    )
    c3_ge_naive = summary["g3_submoe_ties"]["acc_median"] >= summary["naive_weight_avg"]["acc_median"]
    c3_beats_naive_ce = sum(1 for r in runs if r["ci_vs_naive_avg_ce"]["ci_low"] > 0) >= 3
    c4_real_weight_change = all(r["merged_delta_fro_norm"] > 0.0 for r in runs)
    breaks_beta = g3_err_med < beta_med

    if c1_beats_best_single and c2_beats_random and c4_real_weight_change and (c3_ge_naive or c3_beats_naive_ce):
        verdict = "G3_V2_PASS"
    elif c1_beats_best_single and c2_beats_random and c4_real_weight_change:
        verdict = "G3_V2_PARTIAL"
    else:
        verdict = "G3_V2_FAIL"

    print(f"\n裁决: {verdict} (C1={c1_beats_best_single}, C2={c2_beats_random}, C3_ge_naive={c3_ge_naive}, C3_ce={c3_beats_naive_ce}, C4_dw={c4_real_weight_change}, breaks_beta={breaks_beta})")

    script_bytes = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    sha = hashlib.sha256(script_bytes).hexdigest()
    out = {
        "generation": "87.0",
        "slug": "v87_g3_submoe_entry",
        "script_sha256": sha,
        "verdict": verdict,
        "protocol": {
            "backbone": "google/bert_uncased_L-4_H-256_A-4 (layer[3] real FFN)",
            "dataset": "AG_News 640 balanced (160/class), SplitGuard 320/128/192",
            "experts": "4 topic-specialized LoRA-rank-8 full-FFN deltas (main class weight 1.0, others 0.05)",
            "merge_method": "Sub-MoE functional-output cosine redundancy weighting + TIES trim/elect/disjoint merge",
            "hp_selection": "density & scale selected strictly on val CE (zero test access)",
            "seeds": list(SEEDS),
            "note": "同构底座真实权重级合并 (“相消相融”), 零路由器、单次前向推理。",
        },
        "identifiability_note": id_info,
        "summary": summary,
        "beta_wall_median": beta_med,
        "oracle_upper_bound_median": 1.0 - beta_med,
        "g3_error_median": g3_err_med,
        "breaks_beta_wall": breaks_beta,
        "criteria": {
            "C1_beats_best_single_3of5_ci": c1_beats_best_single,
            "C2_beats_random_merge_3of5_ci": c2_beats_random,
            "C3_ge_naive_weight_avg_acc": c3_ge_naive,
            "C3_beats_naive_weight_avg_ce_3of5_ci": c3_beats_naive_ce,
            "C4_real_nonzero_weight_delta": c4_real_weight_change,
        },
        "runs": runs,
    }
    res_dir = THIS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"写入: {dst}")


if __name__ == "__main__":
    main()
