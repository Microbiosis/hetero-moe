"""v86_ladder_retask.task — 非退化目标构造与基线（纯 torch，不 import 任何 research.* 子包）。

背景：v10/v14/v15/v41 的对齐器阶梯用「类内恒定、沿序列恒定」的目标，常值预测器的
MSE 恰为 0.221354，训练后的对齐器全部塌到该地板（见 docs/rerun_2026-12-13/FINDINGS.md）。
本模块给出修正后的目标：

    t_i[s] = normalize( mean_m ( Q_m · h_{i,m}[s] ) )

  - Q_m 是按 seed 固定的（伪）正交投影，形状 [d_shared, D_m]，每个模态一份；
  - 目标因此**逐样本不同**（取决于该样本三个模态的噪声抽样）且**逐位置不同**；
  - 常值预测器不再最优：它的 MSE 等于目标的总方差（constructive baseline，可解析算）。
"""
from __future__ import annotations

from typing import List, Sequence

import torch


def orthogonal_projection(in_dim: int, out_dim: int, seed: int) -> torch.Tensor:
    """返回 [out_dim, in_dim] 的半正交矩阵，使用时 h @ m.t()。

    正交性落在较小的一侧：
      out >= in : m^T m = I_in  （等距嵌入，QR 的瘦 Q）
      out <  in : m m^T = I_out （降维投影，对转置做 QR）
    """
    if in_dim <= 0 or out_dim <= 0:
        raise ValueError(f"维度必须为正: in_dim={in_dim}, out_dim={out_dim}")
    g = torch.Generator().manual_seed(int(seed))
    if out_dim >= in_dim:
        b = torch.randn(out_dim, in_dim, generator=g, dtype=torch.float64)
        q, r = torch.linalg.qr(b)
        signs = torch.sign(torch.diagonal(r))
        signs[signs == 0] = 1.0
        m = q * signs
    else:
        b = torch.randn(in_dim, out_dim, generator=g, dtype=torch.float64)
        q, r = torch.linalg.qr(b)
        signs = torch.sign(torch.diagonal(r))
        signs[signs == 0] = 1.0
        m = (q * signs).t()
    return m.to(torch.float32).contiguous()


def build_targets(
    h_list: Sequence[torch.Tensor],
    q_list: Sequence[torch.Tensor],
    eps: float = 1e-8,
) -> torch.Tensor:
    """按 ``t = normalize(mean_m Q_m h_m)`` 构造目标，返回 [B, S, d_shared]。"""
    if len(h_list) != len(q_list) or not h_list:
        raise ValueError(f"模态数与投影数不匹配: {len(h_list)} vs {len(q_list)}")
    proj = [h @ q.t() for h, q in zip(h_list, q_list)]
    t = torch.stack(proj, dim=0).mean(dim=0)
    return t / (t.norm(dim=-1, keepdim=True) + eps)


def constant_predictor_mse(train_targets: torch.Tensor, eval_targets: torch.Tensor) -> float:
    """只用训练集均值做常值预测时，在 eval 上的 MSE。"""
    if train_targets.shape[1:] != eval_targets.shape[1:]:
        raise ValueError("train/eval 目标形状不一致")
    # 常值预测器 = 一个与 (样本, 位置) 都无关的固定向量 ⇒ 必须在 batch 与序列两维上同时取均值
    mu = train_targets.reshape(-1, train_targets.shape[-1]).mean(dim=0, keepdim=True)
    flat = eval_targets.reshape(-1, eval_targets.shape[-1])
    return float(((flat - mu) ** 2).mean())


def target_variation(targets: torch.Tensor) -> dict:
    """目标的两个非退化指标：样本间方差与位置间方差。"""
    return {
        "between_sample_var": float(targets.var(dim=0).mean()),
        "between_position_var": float(targets.var(dim=1).mean()),
    }
