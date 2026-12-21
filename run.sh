#!/usr/bin/env bash
# ============================================================================
# 异构 Mixture-of-Experts (Hetero-MoE) v5.1 — 操作入口 (持久化后的统一命令面板)
# 用法: bash run.sh <command>
# ============================================================================
set -euo pipefail
# 仓库根由脚本自身位置推导, 而不是写死绝对路径: 论文 \Srepro 让复现者执行
# `bash run.sh test`, 而写死的 /workspace/hetero-moe 只在作者机器上靠一个自建
# 软链存在 —— 任何克隆者都会在这一行 cd 直接失败。
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

cmd="${1:-help}"
# 把子命令名从 "$@" 里摘掉: 否则它会漏进工具的 argv —— 例如
# `bash run.sh selfcontain` 会执行 `check_self_containment.py selfcontain`,
# 被当成包名过滤而报 "未找到目标包"。守卫是必需的: set -e 下无参 shift 会退出。
[ "$#" -gt 0 ] && shift

case "$cmd" in
    setup)
        # 一键重建环境 (幂等)
        bash setup.sh
        ;;
    test)
        # 转发层一致性: tests/test_*.py 必须 import **自己**的权威副本。
        # 2026-11 之前无此检查, 曾出现 4 个转发层全部指向 v45 的包 —— 因为每个文件
        # 都有 ≥1 PASS, run.sh 的"零 PASS 判失败"防不住"指错对象"这种假绿。
        python3 - <<'PYEOFCHK'
import re, sys, pathlib
bad = []
for f in sorted(pathlib.Path("tests").rglob("test_*.py")):
    src = f.read_text(encoding="utf-8")
    m = re.search(r"from (research\.[\w\.]+)\.tests\.test_package import", src)
    if not m:
        continue
    tgt = m.group(1).split(".")[-1]
    if f.name != f"test_{tgt}.py":
        bad.append((f.name, tgt))
if bad:
    for n, t in bad:
        print(f"  [转发层错配] {n} 实际指向 {t}", file=sys.stderr)
    sys.exit(1)
PYEOFCHK
        [ $? -ne 0 ] && { echo "✗ 转发层指向错误, 套件结果不可信"; exit 1; }
        # 全套 V&V 测试
        # 注意: 原本此处未防 set -e —— 某个测试若输出 0 条 [PASS] (例如 import 失败),
        # `grep -c` 返回 1 会让整段脚本提前退出, 导致后续测试被静默跳过且"合计"行不打印.
        # 改为: 单个测试失败只计数, 照常跑完全部并给出失败清单.
        echo "=== 全套 V&V 测试 ==="
        total=0; pass=0; nfail=0; nfiles=0; faillist=""
        while IFS= read -r t; do
            nfiles=$((nfiles+1))
            if out=$(python3 "$t" 2>&1); then
                rc=0
            else
                rc=$?
            fi
            filtered=$(printf '%s\n' "$out" | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning" || true)
            n=$(printf '%s\n' "$filtered" | grep -c "\[PASS\]" || true)
            rc_line=$(printf '%s\n' "$filtered" | grep -E "^\[FAIL\]|合计:" | tail -1 || true)
            # pytest 风格文件没有脚本 main：直接执行会 rc=0 但不打印 [PASS]。
            # 这种情况下自动回退到 pytest，避免把真实通过误判为失败。
            if [ "$rc" -eq 0 ] && [ "$n" -eq 0 ]; then
                if pytest_out=$(python3 -m pytest "$t" -q 2>&1); then
                    pytest_rc=0
                else
                    pytest_rc=$?
                fi
                pytest_n=$(printf '%s\n' "$pytest_out" | grep -oE '[0-9]+ passed' | head -1 | cut -d' ' -f1 || true)
                if [ "$pytest_rc" -eq 0 ] && [ -n "$pytest_n" ] && [ "$pytest_n" -gt 0 ]; then
                    filtered="$pytest_out"
                    n="$pytest_n"
                    rc=0
                    rc_line=$(printf '%s\n' "$filtered" | grep -E '^\[FAIL\]|合计:|passed' | tail -1 || true)
                fi
            fi
            # 零通过时把输出末尾一并带出来: 这类失败常是 import 崩了或被 OOM 杀掉,
            # 不留痕迹就只剩"无输出/无 PASS 标记", 分不清是代码坏了还是环境问题。
            out_tail=$(printf '%s\n' "$filtered" | grep -v '^[[:space:]]*$' | tail -2 | tr '\n' ' ' || true)
            total=$((total+n)); pass=$((pass+n))
            failed=0
            [ "$rc" -ne 0 ] && failed=1
            [ "$n" -eq 0 ] && failed=1
            printf '%s\n' "$filtered" | grep -q '\[FAIL\]' && failed=1
            if [ "$failed" -ne 0 ]; then
                nfail=$((nfail+1))
                faillist="$faillist $(basename "$t")"
                echo "  $(basename $t): $n PASS, rc=$rc  ✗ ${rc_line:-无 [FAIL]/合计 行}"
                if [ -n "$out_tail" ]; then echo "      末尾输出: $out_tail"; fi
            else
                echo "  $(basename $t): $n PASS"
            fi
        done < <(find tests -type f -name 'test_*.py' | sort)
        echo "  ----------------------------"
        if [ "$nfail" -gt 0 ]; then
            echo "  失败文件 ($nfail):$faillist"
        fi
        # 判定只看 nfail: pass 与 total 同步自增、恒相等, 早前的 `pass -eq total`
        # 比较是死逻辑。且零通过文件会整体从比值里消失 —— 失败时照样显示 100%
        # (实测出现过 `合计: 319/319 ✗ HAS FAILURE`), 只扫比值就会误判为绿。
        if [ "$nfail" -eq 0 ]; then status="✓ ALL GREEN"; else status="✗ HAS FAILURE"; fi
        echo "  合计: $pass/$total $status  ($nfiles 个测试文件, $nfail 个失败)"
        [ "$nfail" -eq 0 ]
        ;;
    core)
        # v5.1 核心 + 评测 + 审计回归 (66 项)
        python3 -m pytest \
            tests/governance/test_audit_regressions.py \
            tests/governance/test_eval_gate_regressions.py \
            tests/core/test_fusion.py tests/core/test_router.py tests/core/test_quant.py \
            tests/core/test_losses.py tests/core/test_train_infer.py \
            tests/core/test_v5_core_remediation.py tests/core/test_brain_domains_core.py -q
        ;;
    v84)
        # v84 全历史固有缺陷修复权威测试 (10 项)
        python3 tests/research/weight_fusion/test_v84_inherent_flaw_remediation.py
        ;;
    v85)
        # v85 真模型分类 + 潜在下一状态 + 工程审计权威测试 (12 项)
        python3 tests/research/weight_fusion/test_v85_true_model_downstream_gate.py
        ;;
    eval-gate)
        # 防泄漏下游门禁端到端自检
        python3 -m tools.governance.eval_gate --self-check
        ;;
    status)
        # 从机器可读来源重建唯一状态入口
        python3 -m tools.governance.current_status --write
        ;;
    doccheck)
        # 检查版本、裁决、指标、测试数、页数与命令口径
        python3 -m tools.governance.check_doc_consistency
        ;;
    v5)
        # v5.0-α §7 验收 (含 span + rerank, 18 项)
        python3 -m examples.core.run_v5_alpha_verification 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    hprime)
        # H' 粒度匹配原理验证 (可复现)
        python3 -m examples.core.run_v5_1_per_token_experiment 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    rerank)
        # Rerank span 融合端到端
        python3 -m examples.core.run_rerank_span_example 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v6)
        # V6.0 跨架构族异构模态融合 (TinyBERT+TinyLlama+ViT-tiny, 5 seeds)
        python3 -m examples.research_lines.routing_evolution.run_v6_cross_modal_fusion 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v7a)
        # V7.0 跨架构 Attn + FFN 双路由 (TinyBERT+TinyLlama+ViT, 5 seeds)
        python3 -m examples.research_lines.routing_evolution.run_v7_cross_arch 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v7b)
        # V7.0 同架构多任务 Attn + FFN 双路由 (3 × TinyBERT, 5 seeds)
        python3 -m examples.research_lines.routing_evolution.run_v7_same_arch_multitask 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v8)
        # V8.0 全局中枢三路线 (baseline / C-1 / C-2 / C-3 × 5 seeds)
        python3 -m examples.research_lines.routing_evolution.run_v8_full 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v33)
        # V33.0 「1大+N小」异构规模融合 (原快照 v7.0; MSA-4B浅层+0.6b, 5 seeds)
        V33_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v33_one_big_many_small 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v34)
        # V34.0 DMN 潜意识联想层 (原快照 v8.0; 跨专家×跨时刻联想 vs v33线性路由, 5 seeds)
        V34_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v34_dmn_subconscious 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v35)
        # V35.0-α 大模型容器+异质入口注入 (原快照 v9.0-α; 负结果; tabldm 源码已就位于 /workspace/xiaomi-tabldm)
        V35_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v35_container_entries 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v36)
        # V36.0 α2 跨模态验证 (原快照 v9.0-α2; 修复 v35 的 prefix 塌缩; 5 seeds, k-NN)
        V36_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v36_alpha2_knn 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v37)
        # V37.0 β 自训练预测编码入口 (原快照 v9.0-β; 4 臂对照; 5 seeds)
        V37_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v37_b_selftrained_entry 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v38)
        # V38.0 γ 真实数据跨模态验证 (原快照 v9.0-γ; Adult XOR + 5 臂; 边界结果)
        V38_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v38_g_adult_boundary 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v39)
        # V39.0 γ2 加性 vs 交互融合框架 (原快照 v9.0-γ2; adult+concat; 修正 v38 架构伪边界)
        V39_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v39_g2_interaction 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v39add)
        # V39.0 γ2 add 模式 (复现 v38/γ 旧加性框架, 供对照)
        V39_FUSION=add V39_BIG_LAYERS=1 python3 -m examples.research_lines.scale_heterogeneous.run_v39_g2_interaction 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v48)
        # V48.0 投影空间: 空间尺寸诊断 + 三臂可训练性 A/B (A 冻结 / B 只解冻 P_m / C 全解冻)
        # 分批跑: V48_PROTOCOLS=P1_v33parity V48_TASKS=T bash run.sh v48
        python3 -m examples.research_lines.aligner.run_v48_projection_space 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v49)
        # V49.0 投影空间三重检验: 非线性 x 条件依赖 x 样本量 (2x2 析因, 15 格)
        # 分批跑 (每格一跑, 便于远端续跑): V49_SIZES=S32 V49_ARMS=NL_cond bash run.sh v49
        python3 -m examples.research_lines.aligner.run_v49_projection_space 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v50)
        # V50.0 「融合收益从哪来」审计: 双探针 (源专家身份 vs 目标类别) + proxy 对齐对照
        python3 -m examples.research_lines.aligner.run_v50_fusion_gain_audit 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v51)
        # V51.0 架构异构线 (v6/v7) 融合收益审计: 目标置换对照 + 有意义空间 + 探针
        python3 -m examples.research_lines.aligner.run_v51_arch_fusion_audit 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v52)
        # V52.0 独立复算 v50/v51 的探针结论 (重写实现 + 预登记判决 C1a/C1b/C1c/C2/C3)
        python3 -m examples.research_lines.aligner.run_v52_independent_audit 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v53)
        # V53.0 第三审: 独立复算 (值域分割 + 三族探针 + 残差抬升 + 跨底座一致性)
        python3 -m examples.research_lines.aligner.run_v53_third_audit 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v54)
        # V54.0 评价器换轨: MSE → {高斯 NLL, CE} | 同网格, 三档配对, 不降级
        # 先自检产物血缘: python3 -m tools.artifacts.check_artifacts research/aligner/v54_evaluator_swap
        python3 -m examples.research_lines.aligner.run_v54_evaluator_swap 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    v58)
        # V58.0 膜/面积律: S(A) 与 chi 在真实表征上的读数 (RT 公式的可算形式)
        python3 -m examples.research_lines.aligner.run_v58_entanglement_area 2>&1 | grep -v -i "warning\|UserWarning"
        ;;
    v57)
        # V57.0 自适应维度: 空间优先, 维度是状态 (r(t) 轨迹)
        python3 -m examples.research_lines.aligner.run_v57_adaptive_dimension 2>&1 | grep -v -i "warning\|UserWarning"
        ;;
    v54-smoke)
        # 不用模型权重的冒烟 (只验证训练/判决逻辑)
        V54_SMOKE=1 V54_SEEDS=1 V54_STEPS=8 V54_DSHARED=96 \
            python3 -m examples.research_lines.aligner.run_v54_evaluator_swap 2>&1 | grep -v -i "warning\|UserWarning"
        ;;
    v55)
        # V55.0 中枢带宽: 融合算子的秩判据 (只读实测, 不训练, 不加载底座权重, ~40s)
        python3 research/aligner/v55_hub_bandwidth/measure.py 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    e2e)
        # §8.1-8.3 端到端仿真
        python3 -m examples.core.run_e2e_simulation 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    baseline)
        # §7 原型逐字节基线 (可追溯性锚点)
        python3 -m examples.core.verify_spec_prototype 2>&1 | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        ;;
    smoke)
        # 最小冒烟: 验证包可全局 import + 依赖正常
        python3 -c "import torch, numpy, hetero_moe as hf; print('torch', torch.__version__, '| numpy', numpy.__version__, '| hetero_moe', hf.__version__)"
        ;;
    importcheck)
        # 验证持久化: 从临时目录 import，避免依赖仓库工作目录
        tmp_dir="$(mktemp -d)"
        (cd "$tmp_dir" && python3 -c "import hetero_moe; print('全局 import OK from temp dir:', hetero_moe.__version__)")
        rmdir "$tmp_dir" 2>/dev/null || true
        ;;
    generations)
        # L2 交付自包含: 每代自带 MANIFEST/SPEC/results/tests
        python3 -m tools.governance.validate_generations "$@" 2>&1 \
            | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        exit "${PIPESTATUS[0]}"
        ;;
    selfcontain)
        # L1 import 自包含 (包能否单独 import, 有无未声明跨线引用)
        #
        # 2026-10-11: 显式加 --strict。此前本分支**不带** --strict, 而
        # check_self_containment.py 在非 strict 模式下**静默忽略**跨线引用
        # (工具自己的注释称之为 "a genuine false-green risk") —— 也就是说
        # `run.sh selfcontain` 一直在报 "normal mode 全部通过", 与实际跨线数量无关。
        # 另: 管道会吞掉 python3 的退出码, 故用 PIPESTATUS 取真实结果。
        # 注意用 exit 而非 return —— case 分支里 return 只在函数/被 source 时合法。
        python3 -m tools.governance.check_self_containment --strict "$@" 2>&1 \
            | grep -v -i "warning\|numpy: No\|functional_tensor\|_conversion\|UserWarning"
        exit "${PIPESTATUS[0]}"
        ;;
    verify)
        # 验收组合: 文档口径 + 全量测试 + L1 import 自包含 + L2 交付自包含
        echo "=== 1/4 文档口径一致性 ==="
        bash run.sh doccheck || { echo "✗ 文档口径不一致"; exit 1; }
        echo "=== 2/4 全量测试 ==="
        bash run.sh test || { echo "✗ 全量测试失败"; exit 1; }
        echo "=== 3/4 L1 import 自包含 (--strict) ==="
        bash run.sh selfcontain || { echo "✗ L1 存在未声明跨线引用"; exit 1; }
        echo "=== 4/4 L2 交付自包含 ==="
        python3 -m tools.governance.validate_generations 2>&1 | tail -4
        rc=${PIPESTATUS[0]}
        [ "$rc" -eq 0 ] || { echo "✗ L2 校验失败"; exit "$rc"; }
        echo "=== verify 四步全部通过 ==="
        ;;
    clean)
        find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
        echo "已清理 __pycache__"
        ;;
    *)
        cat <<EOF
异构 Mixture-of-Experts (Hetero-MoE) v5.1 — 命令面板
用法: bash run.sh <command>

当前入口:
  setup       一键重建环境 (幂等, rootfs 重置后执行此命令即可恢复)
  test        全套 V&V 测试 (109 个测试文件，自动识别脚本 / pytest 风格并严格检查退出码)
  core        v5.1 核心 / 评测 / 审计回归 (66 项)
  v84         v84 固有缺陷修复权威测试 (10 项)
  v85         v85 真模型分类 + 潜在下一状态 + 工程审计 (12 项)
  eval-gate   防泄漏下游门禁端到端自检
  status      重建 docs/CURRENT_STATUS.md 唯一状态入口
  doccheck    文档口径一致性检查 (版本/裁决/指标/页数/命令)
  smoke       最小冒烟测试 (验证依赖 + 包版本)
  importcheck 从临时目录验证全局 import
  generations L2 交付自包含 (88 世代包 + 治理范围审计)
  selfcontain L1 import 自包含 (--strict)
  verify      验收组合: doccheck + test + selfcontain + generations
  clean       清理 __pycache__

历史实验入口:
  v5          v5.0-α §7 验收 (含 span + rerank)
  hprime      H' 粒度匹配原理验证 (可复现)
  rerank      Rerank span 融合端到端
  v6          V6.0 跨架构族异构模态融合 (TinyBERT+TinyLlama+ViT, 5 seeds)
  v7a         V7.0 跨架构 Attn + FFN 双路由 (TinyBERT+TinyLlama+ViT, 5 seeds)
  v7b         V7.0 同架构多任务双路由 (3 × TinyBERT, 5 seeds, 隔离架构异构)
  v8          V8.0 全局中枢三路线 (baseline/C-1/C-2/C-3 × 5 seeds, 跨架构)
  v33         V33.0 「1大+N小」异构规模融合 (原快照 v7.0; MSA-4B浅层+0.6b, 5 seeds)
  v34         V34.0 DMN 潜意识联想层 (原快照 v8.0; 联想涌现 vs v33 线性路由, 5 seeds)
  v35         V35.0-α 大模型容器+异质入口注入 (原快照 v9.0-α; 负结果, tabldm 已就位)
  v36         V36.0 α2 跨模态验证 (原快照 v9.0-α2; 修复 v35 prefix 塌缩; k-NN)
  v37         V37.0 β 自训练预测编码入口 (原快照 v9.0-β; 4 臂; 入口参与梯度)
  v38         V38.0 γ 真实数据跨模态 (原快照 v9.0-γ; Adult XOR + 5 臂; 边界结果)
  v39         V39.0 γ2 加性 vs 交互融合 (原快照 v9.0-γ2; adult+concat; 修正 v38)
  v39add      V39.0 γ2 add 模式 (复现 v38 旧加性框架, 对照用)
  e2e         §8.1-8.3 端到端仿真
  baseline    §7 原型逐字节基线
EOF
        ;;
esac