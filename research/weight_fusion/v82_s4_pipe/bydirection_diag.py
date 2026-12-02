# -*- coding: utf-8 -*-
"""分方向诊断 (post_hoc_only) —— P5c / P5d / P2′ 的**分方向**读数 (arm0 基线 / 同层 vs 跨层).

问题: SPEC §4.1 的分方向表 (哪个方向更强、arm0 基线多高、同层 vs 跨层) 之前是**临时算的**,
没有落进任何产物 => 无法核验。本脚本把它固定成包内产物 results/diag_bydirection.json.

口径 (全部从 results/blocks.jsonl 重算, 与正式跑批同一份 checkpoint):
  - 块 = (方向, 源层, 读出层); 观测 = 该块 × 5 个 nuisance 种子;
  - P5c 增量 = r2_q(arm1) − r2_q(arm0); P5d 增量 = r2_o(arm1) − r2_o(arm0);
  - 块统计量 = 块内 5 个种子差值的中位数; 块级中位 = 各块统计量的中位;
  - P2′ 同层组 = 源层 == 读出层 的块; 跨层组 = 其余块.

不参与 S4-P 的任何裁决, 不推翻任何阈值; 正式判据以 results/metrics.json 为准.

用法: python research/weight_fusion/v82_s4_pipe/bydirection_diag.py
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
ARMS = ('arm0_pipe_zero', 'arm1_slot_Q', 'arm2_wrong_slot_O', 'arm3_random_dir')
DIRECTIONS = ('Qwen->BERT', 'BERT->Qwen')


def load_blocks():
    with open(PKG / 'results' / 'blocks.jsonl', encoding='utf-8') as f:
        rows = [json.loads(l) for l in f if l.strip()]
    bl = collections.defaultdict(dict)
    for r in rows:
        key = (r['direction'], int(r['source_layer']), int(r['target_layer']))
        bl[key].setdefault(r['arm'], {})[int(r['seed'])] = r
    return bl


def delta_obs(bl, keys, arm_a, arm_b, field):
    """返回 [(块键, 观测差值)] 与各块的块统计量."""
    obs, per_block = [], collections.defaultdict(list)
    for key in keys:
        aa = bl[key].get(arm_a, {})
        bb = bl[key].get(arm_b, {})
        for s in sorted(set(aa) & set(bb)):
            va, vb = aa[s].get(field), bb[s].get(field)
            if va is None or vb is None:
                continue
            d = float(va) - float(vb)
            obs.append(d)
            per_block[key].append(d)
    block_stat = {k: float(np.median(v)) for k, v in per_block.items()}
    return obs, block_stat


def summarize(obs, block_stat):
    o = np.array(obs, dtype=float)
    bs = np.array(list(block_stat.values()), dtype=float)
    return {
        'n_obs': int(o.size),
        'n_blocks': int(bs.size),
        'median_obs_delta': float(np.median(o)) if o.size else None,
        'n_positive_obs': int((o > 0).sum()),
        'median_block_delta': float(np.median(bs)) if bs.size else None,
        'mean_block_delta': float(bs.mean()) if bs.size else None,
    }


def main():
    bl = load_blocks()
    text_keys = sorted(k for k in bl if k[0] in DIRECTIONS)
    out = {
        'role': 'post_hoc_only —— **分方向诊断**, 不参与 S4-P 任何裁决, 不推翻任何阈值',
        'question': 'P5c / P5d / P2′ 的分方向读数 (哪个方向更强 / arm0 基线多高 / 同层 vs 跨层)',
        'definitions': {
            'block': '(方向, 源层, 读出层); 观测 = 块 × 5 个 nuisance 种子',
            'P5c_delta': 'r2_q(arm1_slot_Q) − r2_q(arm0_pipe_zero)',
            'P5d_delta': 'r2_o(arm1_slot_Q) − r2_o(arm0_pipe_zero)',
            'arm0_baseline_r2_q': 'arm0_pipe_zero 的正文 token 级 r2_q (绝对值; 不是穿透量)',
            'P2_prime_groups': '同层组 = 源层 == 读出层 的块; 跨层组 = 其余块; 统计量 = 块级中位',
        },
        'source': 'results/blocks.jsonl (与正式跑批同一份 checkpoint)',
        'directions': {},
    }
    for d in list(DIRECTIONS) + ['ALL']:
        keys = text_keys if d == 'ALL' else [k for k in text_keys if k[0] == d]
        p5c_obs, p5c_bstat = delta_obs(bl, keys, 'arm1_slot_Q', 'arm0_pipe_zero', 'r2_q')
        p5d_obs, p5d_bstat = delta_obs(bl, keys, 'arm1_slot_Q', 'arm0_pipe_zero', 'r2_o')
        base = [float(bl[k]['arm0_pipe_zero'][s]['r2_q'])
                for k in keys for s in sorted(bl[k].get('arm0_pipe_zero', {}))]
        same = [v for k, v in p5c_bstat.items() if k[1] == k[2]]
        cross = [v for k, v in p5c_bstat.items() if k[1] != k[2]]
        rec = {
            'n_blocks': len(keys),
            'P5c_r2q_delta': summarize(p5c_obs, p5c_bstat),
            'P5d_r2o_delta': summarize(p5d_obs, p5d_bstat),
            'arm0_baseline_r2_q': {
                'n_obs': len(base),
                'median': float(np.median(base)) if base else None,
                'max': float(max(base)) if base else None,
            },
            'P2_prime': {
                'n_same_layer': len(same),
                'n_cross_layer': len(cross),
                'median_same_layer': float(np.median(same)) if same else None,
                'median_cross_layer': float(np.median(cross)) if cross else None,
            },
        }
        out['directions'][d] = rec
        print('[%s] P5c %+.6f (%d/%d 正) | arm0 基线中位 %.6f | P5d %+.6f (%d/%d 正) | 同层 %+.6f vs 跨层 %+.6f'
              % (d, rec['P5c_r2q_delta']['median_obs_delta'], rec['P5c_r2q_delta']['n_positive_obs'],
                 rec['P5c_r2q_delta']['n_obs'], rec['arm0_baseline_r2_q']['median'],
                 rec['P5d_r2o_delta']['median_obs_delta'], rec['P5d_r2o_delta']['n_positive_obs'],
                 rec['P5d_r2o_delta']['n_obs'], rec['P2_prime']['median_same_layer'],
                 rec['P2_prime']['median_cross_layer']), flush=True)
    out['note'] = '本文件只做分方向诊断; S4-P 的判据 (P5a/P5b/P5c/P5d/P2′/P3①) 与阈值一字未动.'
    p = PKG / 'results' / 'diag_bydirection.json'
    with open(p, 'w', encoding='utf-8', newline=chr(13) + chr(10)) as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('written -> %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
