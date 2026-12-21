"""Unified leakage-safe downstream evaluation gate."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .report import GateReport
from .statistics import paired_bootstrap_ci

class DownstreamEvalGate:
    """统一反泄漏下游任务评测门禁（支持真实分类与序列语言建模 PPL）。"""

    def __init__(
        self,
        n_boot: int = 2000,
        alpha: float = 0.05,
        seed: int = 0,
        require_ci_positive: bool = True,
    ):
        self.n_boot = int(n_boot)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.require_ci_positive = bool(require_ci_positive)

    def evaluate_classification(
        self,
        y_true_test: torch.Tensor,
        fusion_logits_test: torch.Tensor,
        single_logits_test: Dict[str, torch.Tensor],
        y_train_for_majority: torch.Tensor,
        negative_control_logits_test: torch.Tensor,
        split_info: Dict[str, Any],
        identifiability_info: Dict[str, Any],
        cluster_ids: Optional[np.ndarray] = None,
    ) -> GateReport:
        """在严格 held-out test 上裁决融合分类模型是否显著击败所有单底座与阴性对照。"""
        if not single_logits_test:
            raise ValueError("必须提供至少一个单底座/单专家基线 single_logits_test")
        if split_info is None or identifiability_info is None:
            raise ValueError("split_info 与 identifiability_info 均为必填")

        y = y_true_test.detach().cpu().long().reshape(-1)
        f_logits = fusion_logits_test.detach().cpu().float()
        n_cls = int(f_logits.shape[-1])
        assert f_logits.shape[0] == y.shape[0], "fusion_logits 样本数与 y_true 不一致"

        f_pred = f_logits.argmax(dim=-1)
        f_correct = (f_pred == y).float().numpy()
        f_nll = F.cross_entropy(f_logits, y, reduction="none").numpy()
        f_acc = float(f_correct.mean())
        f_ce = float(f_nll.mean())

        # 1. 零参数多数类基线（必须仅用训练集统计众数，避免窥探测试标签分布）
        if y_train_for_majority is None or negative_control_logits_test is None:
            raise ValueError("训练标签基线、阴性对照、split 与 identifiability 信息均为必填")
        ref_y = y_train_for_majority.detach().cpu().long().reshape(-1)
        maj_cls = int(torch.bincount(ref_y, minlength=n_cls).argmax().item())
        maj_acc = float((y == maj_cls).float().mean().item())
        uniform_ce = float(math.log(max(2, n_cls)))

        # 2. 逐个单底座基线
        singles_summary: Dict[str, Dict[str, float]] = {}
        best_acc_name, best_acc_val, best_acc_correct = None, -1.0, None
        best_ce_name, best_ce_val, best_ce_nll = None, float("inf"), None
        for name, s_log in single_logits_test.items():
            sl = s_log.detach().cpu().float()
            assert sl.shape == f_logits.shape, f"单底座 {name} 形状 {sl.shape} != {f_logits.shape}"
            sc = (sl.argmax(dim=-1) == y).float().numpy()
            snll = F.cross_entropy(sl, y, reduction="none").numpy()
            s_acc = float(sc.mean())
            s_ce = float(snll.mean())
            singles_summary[name] = {"accuracy": s_acc, "cross_entropy": s_ce}
            if s_acc > best_acc_val:
                best_acc_val, best_acc_name, best_acc_correct = s_acc, name, sc
            if s_ce < best_ce_val:
                best_ce_val, best_ce_name, best_ce_nll = s_ce, name, snll

        # 3. 与最强单底座的配对 Bootstrap
        acc_boot = paired_bootstrap_ci(
            f_correct, best_acc_correct, n_boot=self.n_boot, alpha=self.alpha, seed=self.seed,
            higher_is_better=True, cluster_ids=cluster_ids,
        )
        ce_boot = paired_bootstrap_ci(
            f_nll, best_ce_nll, n_boot=self.n_boot, alpha=self.alpha, seed=self.seed + 1,
            higher_is_better=False, cluster_ids=cluster_ids,
        )

        # 4. 阴性对照（随机权重 / 置换特征），强制提供
        nl = negative_control_logits_test.detach().cpu().float()
        assert nl.shape == f_logits.shape, f"阴性对照形状 {nl.shape} != {f_logits.shape}"
        nc = (nl.argmax(dim=-1) == y).float().numpy()
        nnll = F.cross_entropy(nl, y, reduction="none").numpy()
        neg_boot = paired_bootstrap_ci(
            f_correct, nc, n_boot=self.n_boot, alpha=self.alpha, seed=self.seed + 2,
            higher_is_better=True, cluster_ids=cluster_ids,
        )
        neg_summary = {
            "accuracy": float(nc.mean()),
            "cross_entropy": float(nnll.mean()),
            "fusion_minus_neg_acc": neg_boot,
        }
        beats_neg = (f_acc > float(nc.mean())) and (neg_boot["ci_low"] > 0.0)

        reasons: List[str] = []
        if split_info is not None and not split_info.get("ok", False):
            reasons.append("split_guard_failed")
        if identifiability_info is not None and not identifiability_info.get("ok", False):
            reasons.append("identifiability_underdetermined")
        if not (f_acc > maj_acc and f_ce < uniform_ce):
            reasons.append(f"failed_zero_param_baseline(acc={f_acc:.4f}<=maj={maj_acc:.4f} or ce={f_ce:.4f}>=unif={uniform_ce:.4f})")
        if not (f_acc > best_acc_val):
            reasons.append(f"failed_best_single_acc({f_acc:.4f}<={best_acc_val:.4f}[{best_acc_name}])")
        if self.require_ci_positive and not (acc_boot["ci_low"] > 0.0 and ce_boot["ci_low"] > 0.0):
            reasons.append(
                f"margin_not_significant(acc_ci_lo={acc_boot['ci_low']:+.4f}, ce_ci_lo={ce_boot['ci_low']:+.4f})"
            )
        if not beats_neg:
            reasons.append("failed_negative_control")

        return GateReport(
            task="classification",
            passed=len(reasons) == 0,
            reasons=reasons,
            metrics={
                "fusion": {"accuracy": f_acc, "cross_entropy": f_ce},
                "zero_param": {"majority_class": maj_cls, "majority_accuracy": maj_acc, "uniform_ce": uniform_ce},
                "singles": singles_summary,
                "best_single_acc": {"name": best_acc_name, "accuracy": best_acc_val},
                "best_single_ce": {"name": best_ce_name, "cross_entropy": best_ce_val},
                "margin_vs_best_single_acc": acc_boot,
                "margin_vs_best_single_ce": ce_boot,
                "negative_control": neg_summary,
                "split": split_info,
                "identifiability": identifiability_info,
            },
        )

    def evaluate_lm(
        self,
        targets_test: torch.Tensor,
        fusion_logits_test: torch.Tensor,
        single_logits_test: Dict[str, torch.Tensor],
        negative_control_logits_test: torch.Tensor,
        split_info: Dict[str, Any],
        identifiability_info: Dict[str, Any],
        ignore_index: int = -100,
        cluster_ids: Optional[np.ndarray] = None,
    ) -> GateReport:
        """在严格 held-out 序列测试集上裁决融合 LM 的 NLL/PPL 是否显著优于所有单底座。"""
        if not single_logits_test:
            raise ValueError("必须提供至少一个单底座基线 single_logits_test")
        if negative_control_logits_test is None:
            raise ValueError("阴性对照为必填项")
        if split_info is None or identifiability_info is None:
            raise ValueError("split_info 与 identifiability_info 均为必填")

        tgt_raw = targets_test.detach().cpu().long()
        targets_were_1d = tgt_raw.ndim == 1
        if targets_were_1d:
            tgt_raw = tgt_raw.unsqueeze(0)
        if tgt_raw.ndim != 2:
            raise ValueError(f"targets_test 必须为 [S] 或 [N, S]，实际 shape={tuple(tgt_raw.shape)}")
        n_seq, seq_len = tgt_raw.shape
        tgt = tgt_raw.reshape(-1)
        valid = tgt != ignore_index
        if not bool(valid.any()):
            raise ValueError("targets_test 中没有有效 token")

        f_log = fusion_logits_test.detach().cpu().float()
        if targets_were_1d and f_log.ndim == 2:
            f_log = f_log.unsqueeze(0)
        V = int(f_log.shape[-1])
        if tuple(f_log.shape[:-1]) != tuple(tgt_raw.shape):
            raise ValueError(f"fusion_logits 形状 {tuple(f_log.shape)} 与 targets {tuple(tgt_raw.shape)} 不一致")

        def _nll_stats(logits: torch.Tensor):
            logits = logits.detach().cpu().float()
            if targets_were_1d and logits.ndim == 2:
                logits = logits.unsqueeze(0)
            flat = logits.reshape(-1, V)
            nll_tok = F.cross_entropy(flat, tgt, ignore_index=ignore_index, reduction="none")
            nll_tok = torch.where(valid, nll_tok, torch.zeros_like(nll_tok))
            seq_sum = nll_tok.reshape(n_seq, seq_len).sum(dim=1)
            seq_count = valid.reshape(n_seq, seq_len).sum(dim=1)
            seq_mean = seq_sum / seq_count.clamp(min=1)
            token_mean = float(seq_sum.sum().item() / valid.sum().item())
            return token_mean, seq_mean.numpy(), (seq_count > 0).numpy()

        f_nll, f_nll_seq, f_seq_valid = _nll_stats(f_log)
        f_ppl = float(math.exp(min(50.0, f_nll)))
        uniform_nll = float(math.log(max(2, V)))
        uniform_ppl = float(V)

        singles_summary: Dict[str, Dict[str, float]] = {}
        best_name, best_nll_val, best_nll_seq = None, float("inf"), None
        for name, s_log in single_logits_test.items():
            snll, snll_seq, _ = _nll_stats(s_log)
            sppl = float(math.exp(min(50.0, snll)))
            singles_summary[name] = {"nll": snll, "ppl": sppl}
            if snll < best_nll_val:
                best_nll_val, best_name, best_nll_seq = snll, name, snll_seq

        boot_clusters = None
        if cluster_ids is not None:
            cluster_arr = np.asarray(cluster_ids).reshape(-1)
            if cluster_arr.size != n_seq:
                raise ValueError("cluster_ids 必须与序列数一致")
            boot_clusters = cluster_arr[f_seq_valid]
        nll_boot = paired_bootstrap_ci(
            f_nll_seq[f_seq_valid], best_nll_seq[f_seq_valid], n_boot=self.n_boot,
            alpha=self.alpha, seed=self.seed, higher_is_better=False, cluster_ids=boot_clusters,
        )

        nnll, nnll_seq, _ = _nll_stats(negative_control_logits_test)
        neg_boot = paired_bootstrap_ci(
            f_nll_seq[f_seq_valid], nnll_seq[f_seq_valid], n_boot=self.n_boot,
            alpha=self.alpha, seed=self.seed + 1, higher_is_better=False, cluster_ids=boot_clusters,
        )
        neg_summary = {
            "nll": nnll,
            "ppl": float(math.exp(min(50.0, nnll))),
            "nll_reduction_vs_neg": neg_boot,
        }
        beats_neg = (f_nll < nnll) and (neg_boot["ci_low"] > 0.0)

        reasons: List[str] = []
        if split_info is not None and not split_info.get("ok", False):
            reasons.append("split_guard_failed")
        if identifiability_info is not None and not identifiability_info.get("ok", False):
            reasons.append("identifiability_underdetermined")
        if not (f_nll < uniform_nll):
            reasons.append(f"failed_uniform_baseline(nll={f_nll:.4f}>=unif={uniform_nll:.4f})")
        if not (f_nll < best_nll_val):
            reasons.append(f"failed_best_single_nll({f_nll:.4f}>={best_nll_val:.4f}[{best_name}])")
        if self.require_ci_positive and not (nll_boot["ci_low"] > 0.0):
            reasons.append(f"nll_reduction_not_significant(ci_lo={nll_boot['ci_low']:+.4f})")
        if not beats_neg:
            reasons.append("failed_negative_control")

        return GateReport(
            task="language_modeling",
            passed=len(reasons) == 0,
            reasons=reasons,
            metrics={
                "fusion": {"nll": f_nll, "ppl": f_ppl},
                "zero_param": {"uniform_nll": uniform_nll, "uniform_ppl": uniform_ppl},
                "singles": singles_summary,
                "best_single": {
                    "name": best_name,
                    "nll": best_nll_val,
                    "ppl": float(math.exp(min(50.0, best_nll_val))),
                },
                "nll_reduction_vs_best_single": nll_boot,
                "ppl_reduction_pct": float((1.0 - f_ppl / max(1e-9, math.exp(min(50.0, best_nll_val)))) * 100.0),
                "negative_control": neg_summary,
                "split": split_info,
                "identifiability": identifiability_info,
            },
        )
