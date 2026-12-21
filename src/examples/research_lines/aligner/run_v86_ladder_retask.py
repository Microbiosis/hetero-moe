"""V86.0 — 对齐器阶梯的任务重构实验。

旧阶梯（v10/v14/v15/v41）的目标类内恒定、沿序列恒定、评估与训练同分布：常值预测器的
MSE 恰为 0.221354，训练后的对齐器全部塌到该地板（见 docs/rerun_2026-12-13/FINDINGS.md）。

本脚本换掉任务构造：
  - 目标 t = normalize(mean_m Q_m h_m)，Q_m 为按 seed 固定的半正交投影 ⇒ 逐样本、逐位置变化；
  - 特征按**训练集**均值中心化（不允许用留出集统计）；
  - 留出集 = 同一批底座输入的不同噪声抽样（噪声级留出，不是内容级留出，SPEC 里写明）。

四臂：linear（冻结随机投影）/ mean / attn / mixture。每臂 5 seeds × 150 steps。
"""
from examples._common.paths import SRC_ROOT

import sys, os
sys.path.insert(0, str(SRC_ROOT))

import hashlib
import json
import statistics

import numpy as np
import torch
import torch.nn.functional as F

from research.aligner.v86_ladder_retask import (
    build_targets,
    constant_predictor_mse,
    orthogonal_projection,
)
from research._primitives.aligners import (
    CrossArchAttnAligner,
    CrossArchMeanAligner,
)
from research.aligner.v13_mixture import MixtureAligner
from research.aligner.v10_embedding.fusion import AlignedFusionLayer
from research.routing_evolution.v8_central import V8Trainer
from examples.research_lines.routing_evolution.run_v8_full import (
    D_SHARED,
    S,
    encode_code,
    encode_image,
    encode_text,
    load_encoders,
    make_pools,
)

SEEDS = 5
STEPS = 150
K_VARIANTS = 8          # 每类 8 个噪声抽样
K_TRAIN = 6             # 前 6 个进训练，后 2 个留出
Q_SEED = 2026
NOISE = 0.1
ARMS = ["linear", "mean", "attn", "mixture"]


def _noisy(h, seed):
    g = torch.Generator().manual_seed(seed)
    return h + NOISE * torch.randn(h.shape, generator=g)


def prepare(encoders):
    """返回 (h_train, h_held, t_train, t_held, dims, pools_raw)。特征只用训练样本统计中心化。"""
    (bert_tok, bert, D_bert, _), (llama_tok, llama, D_llama, _), (vit_proc, vit, D_vit, _) = encoders
    dims = [D_bert, D_llama, D_vit]
    texts = ["cat dog bird", "animal pet wild", "feline canine fowl"]
    codes = ["def hello():", "return True", "pass None"]
    h_text = encode_text(texts, bert_tok, bert)       # [3, S, D_bert]
    h_code = encode_code(codes, llama_tok, llama)     # [3, S, D_llama]
    img = np.random.RandomState(0).randint(0, 256, (224, 224, 3))
    h_img = encode_image(img, vit_proc, vit)          # [1, S, D_vit]

    # 每个类别一个三元组（文本/代码/图像各取同一类索引的输入），变体只换噪声抽样
    per_class = []
    for c in range(3):
        variants = []
        for k in range(K_VARIANTS):
            base = [h_text[c], h_code[c], h_img[0]]
            variants.append([_noisy(h, seed=1000 + 10 * c + k) for h in base])
        per_class.append(variants)

    def stack(sel):
        out = [[] for _ in dims]
        for c in range(3):
            for k in sel:
                for m in range(3):
                    out[m].append(per_class[c][k][m])
        return [torch.stack(x, dim=0) for x in out]

    tr = stack(range(K_TRAIN))
    he = stack(range(K_TRAIN, K_VARIANTS))

    # 中心化：只用训练集每模态的均值
    means = [x.mean(dim=(0, 1), keepdim=True) for x in tr]
    tr = [x - mu for x, mu in zip(tr, means)]
    he = [x - mu for x, mu in zip(he, means)]

    qs = [orthogonal_projection(d, D_SHARED, seed=Q_SEED + i) for i, d in enumerate(dims)]
    return tr, he, build_targets(tr, qs), build_targets(he, qs), dims, qs


def make_layer(arm, dims, pools):
    if arm == "linear":
        aligner = CrossArchMeanAligner(modal_dims=dims, d_shared=D_SHARED)
        for p in aligner.parameters():
            p.requires_grad_(False)
    elif arm == "mean":
        aligner = CrossArchMeanAligner(modal_dims=dims, d_shared=D_SHARED)
    elif arm == "attn":
        aligner = CrossArchAttnAligner(modal_dims=dims, d_shared=D_SHARED, num_heads=4)
    elif arm == "mixture":
        aligner = MixtureAligner(modal_dims=dims, d_shared=D_SHARED, n_shared_experts=4, num_heads=4)
    else:
        raise ValueError(arm)
    return AlignedFusionLayer(
        d_shared=D_SHARED, d_ff=4 * D_SHARED,
        attn_pools=pools, modal_dims=dims, aligner=aligner, c1_alpha=0.1,
    )


def evaluate(layer, h, t):
    layer.eval()
    with torch.no_grad():
        return float(F.mse_loss(layer(h), t))


def run_arm(arm, dims, pools, tr, he, t_tr, t_he, seed):
    torch.manual_seed(seed)
    layer = make_layer(arm, dims, pools)
    untrained_train = evaluate(layer, tr, t_tr)
    untrained_held = evaluate(layer, he, t_he)

    trainer = V8Trainer(layer, lr=1e-2, phase=2)
    layer.train()
    for _ in range(STEPS):
        trainer.optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(layer(tr), t_tr)
        loss.backward()
        trainer.optimizer.step()

    return {
        "seed": seed,
        "train_mse": evaluate(layer, tr, t_tr),
        "heldout_mse": evaluate(layer, he, t_he),
        "untrained_train_mse": untrained_train,
        "untrained_heldout_mse": untrained_held,
    }


def main():
    print("=" * 78)
    print("V86.0 — 对齐器阶梯的任务重构（非退化目标 + 留出评估）")
    print("=" * 78)
    print(f"{len(ARMS)} 臂 × {SEEDS} seeds × {STEPS} steps；训练 {3*K_TRAIN} / 留出 {3*(K_VARIANTS-K_TRAIN)} 样本")
    encoders = load_encoders()
    pools = make_pools(encoders)
    tr, he, t_tr, t_he, dims, _ = prepare(encoders)
    floor = constant_predictor_mse(t_tr, t_he)
    print(f"参数量: 训练 {3*K_TRAIN} / 留出 {3*(K_VARIANTS-K_TRAIN)}")
    print(f"常值预测器（只用训练集均值）held-out MSE = {floor:.6f}")

    results = {a: [] for a in ARMS}
    for arm in ARMS:
        for seed in range(SEEDS):
            r = run_arm(arm, dims, pools, tr, he, t_tr, t_he, seed)
            results[arm].append(r)
            print(f"  [{arm:>7} seed {seed}] train={r['train_mse']:.4f} held={r['heldout_mse']:.4f} "
                  f"(untrained held={r['untrained_heldout_mse']:.4f})")

    print()
    print(f"{'arm':>8} | {'train':>9} | {'held-out':>9} | {'vs floor':>9}")
    print("-" * 46)
    summary = {}
    for arm in ARMS:
        tr_med = statistics.median([r["train_mse"] for r in results[arm]])
        he_med = statistics.median([r["heldout_mse"] for r in results[arm]])
        summary[arm] = {"train_median": tr_med, "heldout_median": he_med}
        print(f"{arm:>8} | {tr_med:>9.4f} | {he_med:>9.4f} | {he_med/floor:>8.2f}x")
    print(f"{'floor':>8} | {'-':>9} | {floor:>9.4f} | {1.0:>8.2f}x")
    print("=" * 78)

    script = os.path.abspath(__file__)
    sha = hashlib.sha256(open(script, "rb").read()).hexdigest()
    out = {
        "generation": "86.0",
        "slug": "v86_ladder_retask",
        "script_sha256": sha,
        "seed": Q_SEED,
        "protocol": {
            "targets": "t = normalize(mean_m Q_m h_m); Q_m 半正交给定 seed; 特征按训练集均值中心化",
            "split": f"同类不同噪声抽样: 训练 variant<{K_TRAIN}, 留出 variant>={K_TRAIN}",
            "split_kind": "noise-level holdout（同一批底座输入的不同抽样，非内容级留出）",
            "steps": STEPS,
            "seeds": SEEDS,
            "floor_definition": "只用训练集均值、与样本和位置都无关的常值预测器，在留出集上的 MSE",
        },
        "constant_floor": floor,
        "arms": {a: {"runs": results[a],
                     "train_median": summary[a]["train_median"],
                     "heldout_median": summary[a]["heldout_median"]} for a in ARMS},
    }
    dst = os.path.join(os.path.dirname(script), "..", "..", "..", "research", "aligner",
                       "v86_ladder_retask", "results")
    dst = os.path.abspath(dst)
    os.makedirs(dst, exist_ok=True)
    path = os.path.join(dst, "metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"写入: {path}")


if __name__ == "__main__":
    main()
