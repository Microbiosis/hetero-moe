"""V85.0 — 真预训练异构底座的 AG_News 分类与潜在下一状态预测门禁权威测试 (12 项)。"""
import hashlib
import json
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_pkg = os.path.dirname(_here)
_root = _pkg
while _root != os.path.dirname(_root) and not os.path.isdir(os.path.join(_root, "hetero_moe")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, _root)

TITLE = "V85.0 真预训练异构底座的 AG_News 分类与潜在下一状态预测门禁 (v5.1)"

METRICS = os.path.join(_pkg, "results", "metrics.json")
DETAILED_RESULTS = os.path.join(_pkg, "results", "v85_true_model_downstream_gate.json")
MANIFEST = os.path.join(_pkg, "MANIFEST.json")
SRC = os.path.join(_pkg, "true_downstream_gate.py")
V84_MANIFEST = os.path.join(_pkg, "..", "v84_inherent_flaw_remediation", "MANIFEST.json")


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sha256_lf(path):
    with open(path, "rb") as f:
        b = f.read().replace(b"\r\n", b"\n")
        return hashlib.sha256(b).hexdigest()


def test_overall_verdict_matches_component_gates():
    """1. 总裁决必须与三个分实验的实际结果一致，不能硬编码 PASS。"""
    m = _load(METRICS)
    cls_pass = m["exp1_real_agnews_classification"]["classification_gate_report"]["passed"]
    latent_pass = m["exp2_latent_next_state_prediction"]["passed"]
    eng_pass = m["exp3_v5_1_engineering_and_brain_isomorphism"]["all_v5_1_checks_passed"]
    expected = "TRUE_MODEL_DOWNSTREAM_GATE_PASS" if cls_pass and latent_pass and eng_pass else "TRUE_MODEL_DOWNSTREAM_GATE_FAIL"
    assert m["verdict"] == expected, (m["verdict"], expected)
    print("[PASS] test_overall_verdict_matches_component_gates (%s)" % m["verdict"])
    return True


def test_result_artifacts_are_identical():
    """canonical metrics.json 与详细结果必须逐字一致，避免相反 verdict。"""
    assert _load(METRICS) == _load(DETAILED_RESULTS)
    print("[PASS] test_result_artifacts_are_identical")
    return True


def test_real_pretrained_models_and_massive_activation_audit():
    """2. 确认使用真 Qwen2.5-0.5B (24L) 与 BERT-L4 底座且实测 Qwen Massive Activation (>50x BERT)"""
    m = _load(METRICS)
    pm = m["pretrained_models"]
    assert "Qwen/Qwen2.5-0.5B-Instruct" in pm["causal_gqa_decoder"]
    assert "google/bert_uncased_L-4_H-256_A-4" in pm["bidir_mha_encoder"]
    assert "AG_News" in pm["dataset"]
    ma = m["exp1_real_agnews_classification"]["real_model_massive_activation_audit"]
    assert ma["qwen_l3_max"] > 500.0
    assert ma["qwen_l3_to_bert_l3_max_ratio"] > 50.0
    assert ma["qwen_massive_constant_consistency"] > 0.85
    print(
        "[PASS] test_real_pretrained_models_and_massive_activation_audit (Qwen L3 max=%.1f vs BERT L3 max=%.2f, ratio=%.1fx)"
        % (ma["qwen_l3_max"], ma["bert_l3_max"], ma["qwen_l3_to_bert_l3_max_ratio"])
    )
    return True


def test_document_level_split_and_identifiability_guards():
    """3. 文档级与视角级三集零重叠划分 (SplitGuard) 及自由度守卫 (IdentifiabilityGuard) 全通过"""
    e1 = _load(METRICS)["exp1_real_agnews_classification"]
    assert e1["doc_split"]["ok"] is True and e1["doc_split"]["overlap_count"] == 0
    assert e1["view_split"]["ok"] is True and e1["view_split"]["overlap_count"] == 0
    assert e1["identifiability"]["ok"] is True
    assert e1["identifiability"]["dof_per_sample"] <= 1.0
    print(
        "[PASS] test_document_level_split_and_identifiability_guards (docs=%d/%d/%d, views=%d/%d/%d, dof/sample=%.3f)"
        % (
            e1["doc_split"]["n_train"],
            e1["doc_split"]["n_val"],
            e1["doc_split"]["n_test"],
            e1["view_split"]["n_train"],
            e1["view_split"]["n_val"],
            e1["view_split"]["n_test"],
            e1["identifiability"]["dof_per_sample"],
        )
    )
    return True


def test_exp1_classification_gate_verdict_is_honest():
    """4. Exp1: 分类门禁必须按文档簇 CI 如实裁决，不得把 ci_low=0 报成 PASS。"""
    rep = _load(METRICS)["exp1_real_agnews_classification"]["classification_gate_report"]
    cm = rep["metrics"]
    acc_ci = cm["margin_vs_best_single_acc"]
    ce_ci = cm["margin_vs_best_single_ce"]
    assert acc_ci["n_clusters"] == 38
    assert cm["fusion"]["accuracy"] > cm["best_single_acc"]["accuracy"]
    assert ce_ci["ci_low"] > 0.0
    assert cm["negative_control"]["fusion_minus_neg_acc"]["ci_low"] > 0.0
    if acc_ci["ci_low"] <= 0.0:
        assert rep["passed"] is False and rep["verdict"] == "FAIL"
        assert any("margin_not_significant" in reason for reason in rep["reasons"])
    else:
        assert rep["passed"] is True and rep["verdict"] == "PASS"
    print(
        "[PASS] test_exp1_classification_gate_verdict_is_honest (v5.1=%.4f vs best_single=%.4f, document-cluster CI=[%+.4f, %+.4f])"
        % (
            cm["fusion"]["accuracy"],
            cm["best_single_acc"]["accuracy"],
            acc_ci["ci_low"],
            acc_ci["ci_high"],
        )
    )
    return True


def test_exp1_v5_1_beats_all_6_single_static_and_unnormalized_baselines():
    """5. Exp1: hetero_moe v5.1 严格击败全部 6 个单底座冻结、单底座内部 LoRA、静态均值与未锁相基线"""
    cm = _load(METRICS)["exp1_real_agnews_classification"]["classification_gate_report"]["metrics"]
    f_acc = cm["fusion"]["accuracy"]
    singles = cm["singles"]
    required = (
        "bert_l4_frozen_probe",
        "qwen_05b_frozen_probe",
        "naive_unnormalized_massive_qwen_bert",
        "static_unrouted_equal_average",
        "bert_l4_single_internal_lora_nofusion",
        "qwen_05b_single_internal_lora_nofusion",
    )
    for arm in required:
        assert arm in singles, f"缺少关键对照基线: {arm}"
        assert f_acc > singles[arm]["accuracy"], (arm, singles[arm], f_acc)
    print(
        "[PASS] test_exp1_v5_1_beats_all_6_single_static_and_unnormalized_baselines (击败全部 6 个对照臂, naive_massive=%.4f -> v5.1=%.4f)"
        % (singles["naive_unnormalized_massive_qwen_bert"]["accuracy"], f_acc)
    )
    return True


def test_exp2_latent_next_state_prediction_passes():
    """6. Exp2: 16 类潜在下一状态预测通过门禁；明确不是词表级 LM PPL。"""
    e2 = _load(METRICS)["exp2_latent_next_state_prediction"]
    assert e2["passed"] is True and e2["verdict"] == "PASS", e2
    assert e2["task"] == "latent_next_state_prediction"
    assert "not vocabulary-level LM" in e2["metrics"]["target_space"]
    latent = e2["metrics"]
    assert latent["nll_reduction_vs_best_single"]["ci_low"] > 0.0
    assert latent["perplexity_reduction_pct"] > 5.0
    assert not any("ppl" in key.lower() for key in latent)
    f_nll = latent["fusion"]["nll"]
    singles = latent["singles"]
    required = (
        "bert_l4_causal_prefix_probe",
        "qwen_05b_causal_prefix_probe",
        "static_unrouted_equal_avg_lm",
        "bert_l4_single_internal_lora_lm",
        "qwen_05b_single_internal_lora_lm",
    )
    for arm in required:
        assert arm in singles, f"缺少潜在下一状态对照基线: {arm}"
        assert f_nll < singles[arm]["nll"], (arm, singles[arm], f_nll)
    print(
        "[PASS] test_exp2_latent_next_state_prediction_passes (16-class perplexity %.2f -> %.2f, -%.1f%%, CI=[+%.4f, +%.4f])"
        % (
            latent["best_single"]["perplexity"],
            latent["fusion"]["perplexity"],
            latent["perplexity_reduction_pct"],
            latent["nll_reduction_vs_best_single"]["ci_low"],
            latent["nll_reduction_vs_best_single"]["ci_high"],
        )
    )
    return True


def test_exp3_v5_1_engineering_and_brain_isomorphism_passed():
    """7. Exp3: hetero_moe v5.1 内部子层 LoRA、训练容量 STE、TP SwiGLU、动量保留与 DeCollapsedLocalInterface 全部通过"""
    e3 = _load(METRICS)["exp3_v5_1_engineering_and_brain_isomorphism"]
    assert e3["all_v5_1_checks_passed"] is True, e3
    assert e3["internal_sublayer_lora_count"] == 5
    assert e3["internal_sublayer_min_grad_norm"] > 0.0
    assert e3["train_capacity_max_tokens_observed"] <= e3["train_capacity_bound"]
    assert e3["tp_swiglu_vs_single_max_diff"] < 1e-5
    assert e3["custom_weight_quant_max_diff"] > 1e-8
    assert e3["phase1_to_phase2_adam_momentum_preserved"] is True
    bd = e3["brain_interface_on_qwen_massive_activations"]
    assert bd["consistency_after"] < 0.05
    assert abs(bd["amplitude_ratio"] - 1.0) < 0.05
    print(
        "[PASS] test_exp3_v5_1_engineering_and_brain_isomorphism_passed (sublayers=%d, tp_diff=%.2e, brain_cons=%.4f, amp_ratio=%.4f)"
        % (
            e3["internal_sublayer_lora_count"],
            e3["tp_swiglu_vs_single_max_diff"],
            bd["consistency_after"],
            bd["amplitude_ratio"],
        )
    )
    return True


def test_zero_cross_line_or_dynamic_loads_in_v85():
    """8. v85 实现脚本完全自包含（零动态加载、零跨研究线 import）"""
    with open(SRC, "r", encoding="utf-8") as f:
        src = f.read()
    for bad in ("spec_from_file_location", "_load_by_path", "research.brain_domains", "v84_inherent_flaw_remediation"):
        assert bad not in src, "v85 实现脚本不应含动态/跨包依赖: %s" % bad
    print("[PASS] test_zero_cross_line_or_dynamic_loads_in_v85 (零跨线与动态加载)")
    return True


def test_provenance_sha256_matches_source():
    """9. 两份结果文件记录的 script_sha256 都必须与源码一致。"""
    source_sha = _sha256_lf(SRC)
    assert _load(METRICS)["script_sha256"] == source_sha
    assert _load(DETAILED_RESULTS)["script_sha256"] == source_sha
    print("[PASS] test_provenance_sha256_matches_source (SHA256 校验通过)")
    return True


def test_current_source_reproduces_stored_verdict():
    """11. 重跑三个实验，确认存储结果可由当前源码复现。"""
    from research.weight_fusion.v85_true_model_downstream_gate.true_downstream_gate import (
        exp1_real_agnews_classification_gate,
        exp2_latent_next_state_prediction_gate,
        exp3_v5_1_engineering_and_brain_isomorphism_audit,
        load_or_extract_real_pretrained_bundle,
    )
    bundle = load_or_extract_real_pretrained_bundle()
    exp1 = exp1_real_agnews_classification_gate(bundle)
    exp2 = exp2_latent_next_state_prediction_gate(bundle)
    exp3 = exp3_v5_1_engineering_and_brain_isomorphism_audit(bundle)
    stored = _load(METRICS)
    assert exp1["classification_gate_report"]["verdict"] == stored["exp1_real_agnews_classification"]["classification_gate_report"]["verdict"]
    assert exp2["verdict"] == stored["exp2_latent_next_state_prediction"]["verdict"]
    assert exp3["all_v5_1_checks_passed"] == stored["exp3_v5_1_engineering_and_brain_isomorphism"]["all_v5_1_checks_passed"]
    print("[PASS] test_current_source_reproduces_stored_verdict")
    return True


def test_lineage_84_to_85_bidirectional():
    """10. 世代谱系 84.0 -> 85.0 双向自洽且 leakage_audit=clean"""
    man = _load(MANIFEST)
    v84 = _load(V84_MANIFEST)
    assert man["version"] == "85.0" and man["generation"]["parent"] == "84.0"
    assert "85.0" in v84["generation"]["children"]
    assert man["leakage_audit"]["status"] == "clean"
    print("[PASS] test_lineage_84_to_85_bidirectional (84.0 -> 85.0 双向自洽)")
    return True


TESTS = [
    test_overall_verdict_matches_component_gates,
    test_result_artifacts_are_identical,
    test_real_pretrained_models_and_massive_activation_audit,
    test_document_level_split_and_identifiability_guards,
    test_exp1_classification_gate_verdict_is_honest,
    test_exp1_v5_1_beats_all_6_single_static_and_unnormalized_baselines,
    test_exp2_latent_next_state_prediction_passes,
    test_exp3_v5_1_engineering_and_brain_isomorphism_passed,
    test_zero_cross_line_or_dynamic_loads_in_v85,
    test_provenance_sha256_matches_source,
    test_lineage_84_to_85_bidirectional,
    test_current_source_reproduces_stored_verdict,
]

if __name__ == "__main__":
    from research._primitives.testing import run_suite

    sys.exit(run_suite(TITLE, TESTS))
