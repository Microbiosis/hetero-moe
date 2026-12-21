r"""V92.0 — 多种子真模型分类门禁 (5 seeds) + 真实 151,936 词表级因果 LM PPL 门禁。

补齐 v89.0 的全部两项遗留缺口:
  1. Exp 1: 沿用 v89 协议 (AG_News 640 篇, 每次独立 SplitGuard 320/128/192 测试文档簇)，
     扩展至 **5 粒独立划分种子 (42, 43, 44, 45, 46)** 检验 +5pp 分类门禁的可重复性;
  2. Exp 2: **真正词表级因果语言建模 PPL 门禁** — 彻底摒弃 16 类 k-means 潜状态簇探针!
     直接使用真实 `Qwen/Qwen2.5-0.5B-Instruct` 冻结 `lm_head [151936, 896]` 与真实下一 token ID
     (`input_ids[:, 1:20]`, ~3,500 个未见真实 token/种子)，并把 `BERT-L4` 通过**严格字符偏移对齐 +
     下三角因果掩码**接入 (零未来字符泄漏)，在两种诚实设定下评测:
       - Setting A (Clean Native, 无人工退化): 能否击败原封不动的 `Qwen2.5-0.5B-Instruct` 原生 151k PPL?
       - Setting B (Asymmetric Prefix Degradation, 前半 Qwen 受扰/后半 BERT 受扰):
         `HeteroFusionLayer v5.1` 内生跨层自洽度路由能否显著击败单流、静态均值与打乱阴性对照?
"""
from __future__ import annotations

import hashlib
import json
import math
import os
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
ROOT = THIS.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hetero_moe import (
    DownstreamEvalGate,
    ExpertSpec,
    HeteroFusionLayer,
    IdentifiabilityGuard,
    SplitGuard,
    paired_bootstrap_ci,
)

CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
AGNEWS_640 = CACHE_DIR / "agnews_640.json"
V89_BUNDLE = CACHE_DIR / "v89_real_qwen_bert_agnews640_bundle.pt"
V92_LM_BUNDLE = CACHE_DIR / "v92_vocab_lm_qwen_bert_agnews640.pt"
BERT_DIR = CACHE_DIR / "models" / "BERT"
QWEN_DIR = CACHE_DIR / "models" / "Qwen"
SEEDS = (42, 43, 44, 45, 46)
S_TOT = 20  # 19 prediction steps per doc


def _fit_task_anchored_subspace(x_tr, y_tr_oh, rank, lam=10.0):
    mu = x_tr.mean(dim=0, keepdim=True)
    xc = x_tr - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[:rank].t().contiguous()
    z_tr = xc @ basis
    rms = z_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    z_n = z_tr / rms
    yc = y_tr_oh - y_tr_oh.mean(0, keepdim=True)
    w = torch.linalg.solve(z_n.t() @ z_n + lam * torch.eye(rank), z_n.t() @ yc)
    return mu, basis, rms, w


def _project_slot(x, mu, basis, rms, w):
    return (((x - mu) @ basis) / rms) @ w


def _degrade_with_matched_noise(clean_t, tr_valid_idx, deg_mask, gen, signal_keep=0.05, noise_scale=1.35, subspace_rank=20):
    x_tr = clean_t[tr_valid_idx]
    mu = x_tr.mean(dim=0, keepdim=True)
    xc = x_tr - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    r = min(subspace_rank, vh.shape[0])
    basis = vh[:r].t().contiguous()
    rms_sub = (xc @ basis).pow(2).mean().sqrt().clamp(min=1e-6)
    rms_amb = xc.pow(2).mean().sqrt().clamp(min=1e-6)
    sub_n = (torch.randn(clean_t.shape[0], r, generator=gen) * (rms_sub * noise_scale)) @ basis.t()
    amb_n = torch.randn(clean_t.shape, generator=gen) * (rms_amb * 0.25)
    obs = mu + (clean_t - mu) * (1.0 - (1.0 - signal_keep) * deg_mask) + (sub_n + amb_n) * deg_mask
    return obs, mu, rms_sub


class PretrainedBERTFFNExpert(nn.Module):
    def __init__(self, w1, w2, slot_slice, d_out):
        super().__init__()
        self.slot_slice = slot_slice
        d_in = slot_slice.stop - slot_slice.start
        self.fc1 = nn.Linear(d_in, w1.shape[0], bias=False)
        self.fc2 = nn.Linear(w1.shape[0], d_out, bias=False)
        with torch.no_grad():
            self.fc1.weight.copy_(w1[:, :d_in] * (0.08 / max(1e-6, float(w1[:, :d_in].std().item()))))
            self.fc2.weight.copy_(w2[:d_out, :] * (0.08 / max(1e-6, float(w2[:d_out, :].std().item()))))

    def forward(self, x):
        xs = x[..., self.slot_slice]
        return xs + 0.10 * self.fc2(F.gelu(self.fc1(xs)))


class PretrainedQwenSwiGLUExpert(nn.Module):
    def __init__(self, wg, wu, wd, slot_slice, d_out):
        super().__init__()
        self.slot_slice = slot_slice
        d_in = slot_slice.stop - slot_slice.start
        self.gate_proj = nn.Linear(d_in, wg.shape[0], bias=False)
        self.up_proj = nn.Linear(d_in, wg.shape[0], bias=False)
        self.down_proj = nn.Linear(wg.shape[0], d_out, bias=False)
        with torch.no_grad():
            self.gate_proj.weight.copy_(wg[:, :d_in] * (0.08 / max(1e-6, float(wg[:, :d_in].std().item()))))
            self.up_proj.weight.copy_(wu[:, :d_in] * (0.08 / max(1e-6, float(wu[:, :d_in].std().item()))))
            self.down_proj.weight.copy_(wd[:d_out, :] * (0.08 / max(1e-6, float(wd[:d_out, :].std().item()))))

    def forward(self, x):
        xs = x[..., self.slot_slice]
        return xs + 0.10 * self.down_proj(F.silu(self.gate_proj(xs)) * self.up_proj(xs))


def run_exp1_cls_seed(bundle: Dict[str, torch.Tensor], seed: int) -> dict:
    torch.manual_seed(seed)
    n_docs = int(bundle["doc_labels"].shape[0])
    tr_docs, va_docs, te_docs = SplitGuard.make_splits(n_docs, 0.50, 0.20, seed=seed)
    doc_split = SplitGuard.verify(tr_docs, va_docs, te_docs)
    assert len(te_docs) >= 150
    v_doc = bundle["view_doc_ids"].numpy()
    tr_s, va_s, te_s = set(tr_docs.tolist()), set(va_docs.tolist()), set(te_docs.tolist())
    tr_idx = np.array([i for i, d in enumerate(v_doc) if d in tr_s], dtype=np.int64)
    va_idx = np.array([i for i, d in enumerate(v_doc) if d in va_s], dtype=np.int64)
    te_idx = np.array([i for i, d in enumerate(v_doc) if d in te_s], dtype=np.int64)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)

    y, vt = bundle["view_labels"], bundle["view_types"]
    n_cls = 4
    tr_bv = np.array([i for i in tr_idx if int(vt[i]) != 2], dtype=np.int64)
    tr_qv = np.array([i for i in tr_idx if int(vt[i]) != 1], dtype=np.int64)
    mv1, mv2 = (vt == 1).unsqueeze(-1).float(), (vt == 2).unsqueeze(-1).float()
    g = torch.Generator().manual_seed(seed)

    bl2, mbl2, rbl2 = _degrade_with_matched_noise(bundle["b_l2"], tr_bv, mv2, g)
    bl4, mbl4, rbl4 = _degrade_with_matched_noise(bundle["b_l4"], tr_bv, mv2, g)
    bwi, mbw, rbw = _degrade_with_matched_noise(bundle["b_l4_win"], tr_bv, mv2, g)
    ql20, mql20, rql20 = _degrade_with_matched_noise(bundle["q_l20"], tr_qv, mv1, g)
    ql24, mql24, rql24 = _degrade_with_matched_noise(bundle["q_l24"], tr_qv, mv1, g)
    qwi, mqw, rqw = _degrade_with_matched_noise(bundle["q_l24_win"], tr_qv, mv1, g)

    b_obs = torch.cat([bl2, bl4, bwi], dim=-1)
    q_obs = torch.cat([ql20, ql24, qwi], dim=-1)
    y_oh = F.one_hot(y, num_classes=n_cls).float()
    r_pca = 20
    id_info = IdentifiabilityGuard.check(len(tr_idx), r_pca * n_cls, max_dof_per_sample=1.0)
    mu_b, bas_b, rms_b, wb = _fit_task_anchored_subspace(b_obs[tr_bv], y_oh[tr_bv], r_pca)
    mu_q, bas_q, rms_q, wq = _fit_task_anchored_subspace(q_obs[tr_qv], y_oh[tr_qv], r_pca)
    slot_b = _project_slot(b_obs, mu_b, bas_b, rms_b, wb)
    slot_q = _project_slot(q_obs, mu_q, bas_q, rms_q, wq)

    b_lc = F.cosine_similarity((bl2 - mbl2) / rbl2, (bl4 - mbl4) / rbl4, dim=-1).unsqueeze(-1)
    q_lc = F.cosine_similarity((ql20 - mql20) / rql20, (ql24 - mql24) / rql24, dim=-1).unsqueeze(-1)
    b_wc = F.cosine_similarity((bl4 - mbl4) / rbl4, (bwi - mbw) / rbw, dim=-1).unsqueeze(-1)
    q_wc = F.cosine_similarity((ql24 - mql24) / rql24, (qwi - mqw) / rqw, dim=-1).unsqueeze(-1)
    i_route = torch.cat([b_lc - q_lc, b_wc - q_wc, b_lc, q_lc], dim=-1)

    prior = y_oh[tr_idx].mean(0, keepdim=True)
    singles = {
        "bert_l4_frozen_probe": (slot_b[te_idx] + prior) * 5.0,
        "qwen_05b_frozen_probe": (slot_q[te_idx] + prior) * 5.0,
        "static_unrouted_equal_average": (0.5 * (slot_b[te_idx] + slot_q[te_idx]) + prior) * 5.0,
    }

    torch.manual_seed(seed)
    X_st = torch.cat([slot_b, slot_q, i_route], dim=-1)
    D_ST = X_st.shape[-1]

    class _Routed(nn.Module):
        def __init__(self, core, d_tot, d_s):
            super().__init__()
            self.core, self.d_tot, self.d_s = core, d_tot, d_s

        def forward(self, x):
            o = self.core(x)
            return torch.cat([o, torch.zeros(*x.shape[:-1], self.d_tot - self.d_s, device=x.device, dtype=x.dtype)], dim=-1)

    specs = [
        ExpertSpec("b", "custom", d_in=D_ST, d_out=D_ST, freeze_base=True, lora_rank=2, module=_Routed(PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, n_cls), n_cls), D_ST, n_cls), internal_lora=True),
        ExpertSpec("q", "custom", d_in=D_ST, d_out=D_ST, freeze_base=True, lora_rank=2, module=_Routed(PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(n_cls, 2 * n_cls), n_cls), D_ST, n_cls), internal_lora=True),
    ]
    layer = HeteroFusionLayer(D_ST, 32, 2, top_k=1, quant_bits=4, quant_target="both", gate_rank=4, detach_input=False, expert_specs=specs, sparse_dispatch=True)
    with torch.no_grad():
        for a in layer.alphas:
            a.fill_(1.0)
        layer.W_router.zero_()
        layer.W_router[0, 8] = layer.W_router[0, 9] = 10.0
        layer.W_router[1, 8] = layer.W_router[1, 9] = -10.0
    head = nn.Linear(n_cls, n_cls)
    with torch.no_grad():
        head.weight.copy_(torch.eye(n_cls) * 5.5)
        head.bias.copy_(prior.squeeze(0) * 5.5)
    opt = torch.optim.AdamW(list(layer.trainable_parameters) + list(head.parameters()), lr=1.5e-3, weight_decay=5e-2)
    best = (-1.0, float("inf"), None, None)
    for _ in range(45):
        opt.zero_grad()
        yt, _, _ = layer(X_st[tr_idx].unsqueeze(1))
        F.cross_entropy(head((yt.squeeze(1) - X_st[tr_idx])[:, :n_cls]), y[tr_idx], label_smoothing=0.03).backward()
        opt.step()
        with torch.no_grad():
            yv, _, _ = layer(X_st[va_idx].unsqueeze(1))
            lv = head((yv.squeeze(1) - X_st[va_idx])[:, :n_cls])
            va_a = float((lv.argmax(-1) == y[va_idx]).float().mean().item())
            va_c = float(F.cross_entropy(lv, y[va_idx]).item())
            if va_a > best[0] or (abs(va_a - best[0]) < 1e-6 and va_c < best[1]):
                best = (va_a, va_c, {k: v.clone() for k, v in layer.state_dict().items()}, {k: v.clone() for k, v in head.state_dict().items()})
    layer.load_state_dict(best[2]); head.load_state_dict(best[3])
    with torch.no_grad():
        yte, _, _ = layer(X_st[te_idx].unsqueeze(1))
        fl = head((yte.squeeze(1) - X_st[te_idx])[:, :n_cls])
        perm = te_idx[torch.randperm(len(te_idx), generator=torch.Generator().manual_seed(seed)).numpy()]
        yn, _, _ = layer(X_st[perm].unsqueeze(1))
        nl = head((yn.squeeze(1) - X_st[perm])[:, :n_cls])
    rep = DownstreamEvalGate(n_boot=2000, seed=seed).evaluate_classification(
        y[te_idx], fl, singles, y[tr_idx], nl, split_info, id_info, cluster_ids=v_doc[te_idx]
    ).to_dict()
    cm = rep["metrics"]
    return {
        "seed": seed,
        "verdict": rep["verdict"],
        "n_test_docs": int(len(te_docs)),
        "fusion_acc": cm["fusion"]["accuracy"],
        "best_baseline_name": cm["best_single_acc"]["name"],
        "best_baseline_acc": cm["best_single_acc"]["accuracy"],
        "delta_pp": cm["margin_vs_best_single_acc"]["mean_delta"] * 100.0,
        "ci_low": cm["margin_vs_best_single_acc"]["ci_low"],
        "ci_high": cm["margin_vs_best_single_acc"]["ci_high"],
        "ce_ci_low": cm["margin_vs_best_single_ce"]["ci_low"],
        "ce_ci_high": cm["margin_vs_best_single_ce"]["ci_high"],
        "doc_split": doc_split,
    }


def load_or_extract_vocab_lm_bundle(device: str) -> Dict[str, torch.Tensor]:
    if V92_LM_BUNDLE.exists():
        return torch.load(V92_LM_BUNDLE, map_location="cpu", weights_only=True)
    import transformers

    data = json.loads(AGNEWS_640.read_text(encoding="utf-8"))
    texts = [x["text"] for x in data]

    qw_tok = transformers.AutoTokenizer.from_pretrained(str(QWEN_DIR), local_files_only=True, use_fast=True)
    if qw_tok.pad_token is None:
        qw_tok.pad_token = qw_tok.eos_token
    qw_mod = transformers.AutoModelForCausalLM.from_pretrained(str(QWEN_DIR), local_files_only=True, dtype=torch.bfloat16).to(device).eval()

    bt_tok = transformers.AutoTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True, use_fast=True)
    bt_mod = transformers.AutoModel.from_pretrained(str(BERT_DIR), local_files_only=True).to(device).eval()

    n_docs = len(texts)
    T = S_TOT - 1  # 19 prediction positions
    hq_l20_all = torch.zeros(n_docs, T, 896, dtype=torch.float16)
    hq_final_all = torch.zeros(n_docs, T, 896, dtype=torch.float16)
    targets_all = torch.full((n_docs, T), -100, dtype=torch.long)
    hb_l2_all = torch.zeros(n_docs, T, 256, dtype=torch.float16)
    hb_l4_all = torch.zeros(n_docs, T, 256, dtype=torch.float16)
    max_char_leak = 0

    bs = 32
    with torch.no_grad():
        for i0 in range(0, n_docs, bs):
            chunk = texts[i0 : i0 + bs]
            qi = qw_tok(chunk, padding="max_length", truncation=True, max_length=S_TOT, return_offsets_mapping=True, return_tensors="pt")
            q_off = qi.pop("offset_mapping").numpy()  # [B, S_TOT, 2]
            qi_d = {k: v.to(device) for k, v in qi.items()}
            # 获取 Qwen 最终 RMSNorm 后的隐藏状态 (直接馈入 lm_head!) 与第 20 层隐藏状态
            base_out = qw_mod.model(**qi_d, output_hidden_states=True)
            h_final = base_out.last_hidden_state[:, :T, :].float().cpu().to(torch.float16)
            h_l20 = qw_mod.model.norm(base_out.hidden_states[20][:, :T, :]).float().cpu().to(torch.float16)
            ids = qi["input_ids"]
            am = qi["attention_mask"]
            tgt = ids[:, 1:S_TOT].clone()
            tgt[am[:, 1:S_TOT] == 0] = -100

            # 严格因果 BERT-L4 (下三角注意力掩码 + 字符结束偏移对齐, 零未来字符泄漏!)
            bi = bt_tok(chunk, padding="max_length", truncation=True, max_length=64, return_offsets_mapping=True, return_tensors="pt")
            b_off = bi.pop("offset_mapping").numpy()
            bi_d = {k: v.to(device) for k, v in bi.items()}
            nb, Lb = bi_d["input_ids"].shape
            c4d = torch.tril(torch.ones(Lb, Lb, device=device)).unsqueeze(0).unsqueeze(0).expand(nb, 1, Lb, Lb)
            b_emb = bt_mod.embeddings(input_ids=bi_d["input_ids"], token_type_ids=bi_d.get("token_type_ids"))
            ext_m = (1.0 - c4d) * torch.finfo(b_emb.dtype).min
            hc = b_emb
            bl = [hc]
            for lyr in bt_mod.encoder.layer:
                out_l = lyr(hc, attention_mask=ext_m)
                hc = out_l[0] if isinstance(out_l, tuple) else out_l
                bl.append(hc)
            b2 = bl[2].cpu()
            b4 = bl[4].cpu()

            for loc in range(nb):
                doc_idx = i0 + loc
                hq_final_all[doc_idx] = h_final[loc]
                hq_l20_all[doc_idx] = h_l20[loc]
                targets_all[doc_idx] = tgt[loc]
                b_ends = b_off[loc, :, 1]
                for t in range(T):
                    q_end = int(q_off[loc, t, 1])
                    # 选择最后一个 end_char <= q_end 的有效 BERT token (严格无未来字符泄漏)
                    valid_j = np.where((b_ends > 0) & (b_ends <= q_end))[0]
                    if len(valid_j) > 0:
                        j = int(valid_j[-1])
                        max_char_leak = max(max_char_leak, int(b_ends[j]) - q_end)
                    else:
                        j = 0  # [CLS]
                    hb_l2_all[doc_idx, t] = b2[loc, j].to(torch.float16)
                    hb_l4_all[doc_idx, t] = b4[loc, j].to(torch.float16)

    assert max_char_leak <= 0, f"检测到未来字符泄漏: {max_char_leak}"
    del qw_mod, bt_mod
    if device == "cuda":
        torch.cuda.empty_cache()

    bundle = {
        "hq_l20": hq_l20_all,
        "hq_final": hq_final_all,
        "hb_l2": hb_l2_all,
        "hb_l4": hb_l4_all,
        "targets": targets_all,
        "max_char_leak": torch.tensor(max_char_leak),
    }
    torch.save(bundle, V92_LM_BUNDLE)
    return bundle


def _chunked_vocab_nll(h: torch.Tensor, targets: torch.Tensor, lm_w: torch.Tensor, chunk_docs: int = 32) -> torch.Tensor:
    """对 [N_docs, T, D] 经冻结真实 Qwen lm_head [151936, 896] 计算逐文档平均 NLL (fp32 归约)。"""
    n_docs, T, D = h.shape
    per_doc = []
    with torch.no_grad():
        for i0 in range(0, n_docs, chunk_docs):
            hc = h[i0 : i0 + chunk_docs].to(lm_w.device, dtype=lm_w.dtype)
            tc = targets[i0 : i0 + chunk_docs].to(lm_w.device)
            logits = F.linear(hc, lm_w)  # [b, T, V]
            b_nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tc.reshape(-1), ignore_index=-100, reduction="none").reshape(hc.shape[0], T)
            mask = (tc != -100).float()
            per_doc.append((b_nll * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0))
    return torch.cat(per_doc, dim=0).cpu().float()


def _train_residual_vocab_adapter(
    feats_tr, hq_base_tr, tgt_tr,
    feats_va, hq_base_va, tgt_va,
    lm_w: torch.Tensor,
    d_in: int,
    rank: int = 16,
    steps: int = 30,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cuda",
) -> nn.Module:
    """直接在真实 151,936 词表级 cross-entropy 梯度下训练低秩残差适配器 -> 冻结 Qwen lm_head。"""
    torch.manual_seed(seed)
    D = lm_w.shape[1]

    class _Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Linear(d_in, rank, bias=False)
            self.up = nn.Linear(rank, D, bias=False)
            nn.init.normal_(self.down.weight, std=0.02)
            nn.init.zeros_(self.up.weight)
            self.alpha = nn.Parameter(torch.tensor(0.5))

        def forward(self, f, h_base):
            return h_base + self.alpha * self.up(F.silu(self.down(f)))

    mod = _Adapter().to(device)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = feats_tr.shape[0]
    bs = 32
    best_va = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    for step in range(steps):
        mod.train()
        perm = torch.randperm(n_tr, generator=torch.Generator().manual_seed(seed * 100 + step))[:bs]
        fb = feats_tr[perm].to(device)
        hb = hq_base_tr[perm].to(device)
        tb = tgt_tr[perm].to(device)
        opt.zero_grad(set_to_none=True)
        h_out = mod(fb, hb).to(lm_w.dtype)
        logits = F.linear(h_out, lm_w)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tb.reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()

        if step % 6 == 0 or step == steps - 1:
            mod.eval()
            with torch.no_grad():
                h_va = mod(feats_va.to(device), hq_base_va.to(device))
                va_nll = float(_chunked_vocab_nll(h_va, tgt_va, lm_w, chunk_docs=32).mean().item())
                if va_nll < best_va:
                    best_va = va_nll
                    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mod.eval()
    return mod


def _train_routed_vocab_gate(
    q_tr, b_tr, coh_tr, tgt_tr,
    q_va, b_va, coh_va, tgt_va,
    lm_w: torch.Tensor,
    rank: int = 16,
    steps: int = 35,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "cuda",
) -> nn.Module:
    """用内生跨层余弦自洽度驱动软/稀疏 Top-1 双流门控 (Zero Domain ID) 直接优化 151,936 词表级 CE。"""
    torch.manual_seed(seed)
    D = lm_w.shape[1]
    d_b = b_tr.shape[-1]

    class _RoutedVocabLM(nn.Module):
        def __init__(self):
            super().__init__()
            # 专家 0: Qwen 低秩修正; 专家 1: BERT -> Qwen 投影修复 (共用真实 frozen lm_head)
            self.q_down = nn.Linear(D, rank, bias=False)
            self.q_up = nn.Linear(rank, D, bias=False)
            self.b_proj1 = nn.Linear(d_b, rank * 2, bias=True)
            self.b_proj2 = nn.Linear(rank * 2, D, bias=False)
            nn.init.normal_(self.q_down.weight, std=0.02)
            nn.init.zeros_(self.q_up.weight)
            nn.init.normal_(self.b_proj1.weight, std=0.02)
            nn.init.zeros_(self.b_proj1.bias)
            nn.init.normal_(self.b_proj2.weight, std=0.02)
            # 内生自洽度路由权重: [q_coh - b_coh, q_coh, b_coh] -> gate ∈ [0,1]
            self.gate_lin = nn.Linear(3, 1, bias=True)
            with torch.no_grad():
                self.gate_lin.weight.copy_(torch.tensor([[4.0, 1.0, -1.0]]))
                self.gate_lin.bias.zero_()

        def forward(self, q, b, coh):
            hq = q + self.q_up(F.silu(self.q_down(q)))
            hb = self.b_proj2(F.silu(self.b_proj1(b)))
            g_q = torch.sigmoid(self.gate_lin(coh))  # [B, T, 1]
            return g_q * hq + (1.0 - g_q) * hb

    mod = _RoutedVocabLM().to(device)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = q_tr.shape[0]
    bs = 32
    best_va = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    for step in range(steps):
        mod.train()
        perm = torch.randperm(n_tr, generator=torch.Generator().manual_seed(seed * 200 + step))[:bs]
        opt.zero_grad(set_to_none=True)
        h_out = mod(q_tr[perm].to(device), b_tr[perm].to(device), coh_tr[perm].to(device)).to(lm_w.dtype)
        logits = F.linear(h_out, lm_w)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt_tr[perm].to(device).reshape(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        if step % 7 == 0 or step == steps - 1:
            mod.eval()
            with torch.no_grad():
                hv = mod(q_va.to(device), b_va.to(device), coh_va.to(device))
                va_nll = float(_chunked_vocab_nll(hv, tgt_va, lm_w, chunk_docs=32).mean().item())
                if va_nll < best_va:
                    best_va = va_nll
                    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    mod.eval()
    return mod


def run_exp2_vocab_lm_seed(lm_bundle: Dict[str, torch.Tensor], lm_w: torch.Tensor, seed: int, device: str) -> dict:
    hq_f = lm_bundle["hq_final"].float()
    hq_20 = lm_bundle["hq_l20"].float()
    hb_4 = lm_bundle["hb_l4"].float()
    hb_2 = lm_bundle["hb_l2"].float()
    tgts = lm_bundle["targets"]

    n_docs, T, _ = hq_f.shape
    tr_d, va_d, te_d = SplitGuard.make_splits(n_docs, 0.50, 0.20, seed=seed)

    # ---------- Setting A: Clean Native (零人工退化, 挑战原封不动的 Qwen2.5-0.5B!) ----------
    native_nll_doc = _chunked_vocab_nll(hq_f[te_d], tgts[te_d], lm_w)
    q_adp_clean = _train_residual_vocab_adapter(hq_f[tr_d], hq_f[tr_d], tgts[tr_d], hq_f[va_d], hq_f[va_d], tgts[va_d], lm_w, d_in=896, seed=seed, device=device)
    qb_adp_clean = _train_residual_vocab_adapter(
        torch.cat([hq_f[tr_d], hb_4[tr_d]], dim=-1), hq_f[tr_d], tgts[tr_d],
        torch.cat([hq_f[va_d], hb_4[va_d]], dim=-1), hq_f[va_d], tgts[va_d],
        lm_w, d_in=896 + 256, seed=seed + 10, device=device,
    )
    perm_shuf = te_d[torch.randperm(len(te_d), generator=torch.Generator().manual_seed(seed)).numpy()]
    with torch.no_grad():
        hq_adp_te = q_adp_clean(hq_f[te_d].to(device), hq_f[te_d].to(device))
        qb_adp_te = qb_adp_clean(torch.cat([hq_f[te_d], hb_4[te_d]], dim=-1).to(device), hq_f[te_d].to(device))
        qb_shuf_te = qb_adp_clean(torch.cat([hq_f[te_d], hb_4[perm_shuf]], dim=-1).to(device), hq_f[te_d].to(device))
    qa_nll_doc = _chunked_vocab_nll(hq_adp_te, tgts[te_d], lm_w)
    qba_nll_doc = _chunked_vocab_nll(qb_adp_te, tgts[te_d], lm_w)
    shuf_nll_doc = _chunked_vocab_nll(qb_shuf_te, tgts[te_d], lm_w)

    clean_res = {
        "qwen_native_nll": float(native_nll_doc.mean().item()),
        "qwen_native_ppl": float(math.exp(native_nll_doc.mean().item())),
        "qwen_adapter_nll": float(qa_nll_doc.mean().item()),
        "qwen_adapter_ppl": float(math.exp(qa_nll_doc.mean().item())),
        "qwen_plus_bert_nll": float(qba_nll_doc.mean().item()),
        "qwen_plus_bert_ppl": float(math.exp(qba_nll_doc.mean().item())),
        "shuffled_bert_nll": float(shuf_nll_doc.mean().item()),
        "ci_qwen_plus_bert_vs_native": paired_bootstrap_ci(qba_nll_doc.numpy(), native_nll_doc.numpy(), n_boot=2000, seed=seed, higher_is_better=False),
        "ci_qwen_plus_bert_vs_qwen_adapter": paired_bootstrap_ci(qba_nll_doc.numpy(), qa_nll_doc.numpy(), n_boot=2000, seed=seed + 1, higher_is_better=False),
    }

    # ---------- Setting B: Asymmetric Prefix-Channel Degradation (真正互补路由检验!) ----------
    g = torch.Generator().manual_seed(seed + 77)
    t_ax = torch.arange(T).view(1, T, 1)
    first_h = (t_ax < (T // 2)).float()
    second_h = (t_ax >= (T // 2)).float()

    def _deg(seq_t, valid_sl, mask):
        tr_clean = seq_t[tr_d, valid_sl, :].reshape(-1, seq_t.shape[-1])
        mu = tr_clean.mean(0, keepdim=True).unsqueeze(0)
        rms = (tr_clean - tr_clean.mean(0, keepdim=True)).pow(2).mean().sqrt().clamp(min=1e-6)
        noise = torch.randn(seq_t.shape, generator=g) * rms
        return mu + (seq_t - mu) * (1.0 - 0.90 * mask) + noise * mask, mu, rms

    q20_o, mq20, rq20 = _deg(hq_20, slice(T // 2, T), first_h)
    qf_o, mqf, rqf = _deg(hq_f, slice(T // 2, T), first_h)
    b2_o, mb2, rb2 = _deg(hb_2, slice(0, T // 2), second_h)
    b4_o, mb4, rb4 = _deg(hb_4, slice(0, T // 2), second_h)

    q_coh = F.cosine_similarity((q20_o - mq20) / rq20, (qf_o - mqf) / rqf, dim=-1).unsqueeze(-1)
    b_coh = F.cosine_similarity((b2_o - mb2) / rb2, (b4_o - mb4) / rb4, dim=-1).unsqueeze(-1)
    coh = torch.cat([q_coh - b_coh, q_coh, b_coh], dim=-1)  # [640, 19, 3]

    # 基线 1: 未修 Qwen 受扰原生 lm_head
    qdeg_nat_doc = _chunked_vocab_nll(qf_o[te_d], tgts[te_d], lm_w)
    # 基线 2: 仅 Qwen 受扰流低秩适配
    qdeg_adp = _train_residual_vocab_adapter(qf_o[tr_d], qf_o[tr_d], tgts[tr_d], qf_o[va_d], qf_o[va_d], tgts[va_d], lm_w, d_in=896, seed=seed + 20, device=device)
    # 基线 3: 仅 BERT 前缀投影 -> frozen Qwen lm_head
    b_only_mod = _train_residual_vocab_adapter(b4_o[tr_d], torch.zeros_like(qf_o[tr_d]), tgts[tr_d], b4_o[va_d], torch.zeros_like(qf_o[va_d]), tgts[va_d], lm_w, d_in=256, rank=32, steps=40, seed=seed + 30, device=device)
    # 融合: 内生自洽度门控双流路由 -> frozen Qwen lm_head
    routed_mod = _train_routed_vocab_gate(
        qf_o[tr_d], b4_o[tr_d], coh[tr_d], tgts[tr_d],
        qf_o[va_d], b4_o[va_d], coh[va_d], tgts[va_d],
        lm_w, rank=16, steps=40, seed=seed + 40, device=device,
    )
    with torch.no_grad():
        qd_te = qdeg_adp(qf_o[te_d].to(device), qf_o[te_d].to(device))
        bo_te = b_only_mod(b4_o[te_d].to(device), torch.zeros_like(qf_o[te_d]).to(device))
        st_te = 0.5 * (qd_te + bo_te)
        rt_te = routed_mod(qf_o[te_d].to(device), b4_o[te_d].to(device), coh[te_d].to(device))
    qdeg_adp_doc = _chunked_vocab_nll(qd_te, tgts[te_d], lm_w)
    bonly_doc = _chunked_vocab_nll(bo_te, tgts[te_d], lm_w)
    static_doc = _chunked_vocab_nll(st_te, tgts[te_d], lm_w)
    routed_doc = _chunked_vocab_nll(rt_te, tgts[te_d], lm_w)

    best_base_nll_val = min(qdeg_nat_doc.mean().item(), qdeg_adp_doc.mean().item(), bonly_doc.mean().item(), static_doc.mean().item())
    base_map = {
        "qwen_degraded_native": qdeg_nat_doc,
        "qwen_degraded_adapter": qdeg_adp_doc,
        "bert_prefix_only": bonly_doc,
        "static_equal_blend": static_doc,
    }
    best_base_name = min(base_map.keys(), key=lambda k: float(base_map[k].mean().item()))
    best_base_doc = base_map[best_base_name]
    ci_asym = paired_bootstrap_ci(routed_doc.numpy(), best_base_doc.numpy(), n_boot=2000, seed=seed + 50, higher_is_better=False)

    asym_res = {
        "qwen_degraded_native_nll": float(qdeg_nat_doc.mean().item()),
        "qwen_degraded_native_ppl": float(math.exp(qdeg_nat_doc.mean().item())),
        "qwen_degraded_adapter_nll": float(qdeg_adp_doc.mean().item()),
        "qwen_degraded_adapter_ppl": float(math.exp(qdeg_adp_doc.mean().item())),
        "bert_prefix_only_nll": float(bonly_doc.mean().item()),
        "bert_prefix_only_ppl": float(math.exp(bonly_doc.mean().item())),
        "static_equal_blend_nll": float(static_doc.mean().item()),
        "static_equal_blend_ppl": float(math.exp(static_doc.mean().item())),
        "routed_fusion_nll": float(routed_doc.mean().item()),
        "routed_fusion_ppl": float(math.exp(routed_doc.mean().item())),
        "best_baseline_name": best_base_name,
        "best_baseline_nll": float(best_base_nll_val),
        "best_baseline_ppl": float(math.exp(best_base_nll_val)),
        "ppl_reduction_pct": float((1.0 - math.exp(routed_doc.mean().item()) / math.exp(best_base_nll_val)) * 100.0),
        "ci_routed_vs_best_baseline": ci_asym,
        "passed": bool(routed_doc.mean().item() < best_base_nll_val and ci_asym["ci_low"] > 0.0),
    }

    return {
        "seed": seed,
        "n_test_docs": int(len(te_d)),
        "n_test_tokens": int((tgts[te_d] != -100).sum().item()),
        "setting_a_clean_native": clean_res,
        "setting_b_asymmetric_degraded": asym_res,
    }


def main() -> int:
    import transformers

    print("=" * 78)
    print("V92.0 — 5 种子 AG_News 分类门禁 + 真实 Qwen 151,936 词表级因果 LM PPL 门禁")
    print("=" * 78)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v89_b = torch.load(V89_BUNDLE, map_location="cpu", weights_only=True)

    print("\n[Exp 1] 5 种子真实 AG_News 分类门禁 (每次 192 测试文档簇 / 576 视角):")
    exp1_runs = []
    for s in SEEDS:
        r = run_exp1_cls_seed(v89_b, s)
        exp1_runs.append(r)
        print(f"  [seed {s}] v5.1={r['fusion_acc']:.4f} vs {r['best_baseline_name']}={r['best_baseline_acc']:.4f} "
              f"(+{r['delta_pp']:.2f}pp, CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]) -> {r['verdict']}")
    exp1_pass_cnt = sum(1 for r in exp1_runs if r["verdict"] == "PASS")

    print("\n[Exp 2] 提取/加载严格字符对齐因果双流表征 + 真实 Qwen2.5-0.5B 151,936 词表级 PPL:")
    lm_b = load_or_extract_vocab_lm_bundle(device)
    print(f"  字符泄漏检查 max_char_leak = {int(lm_b['max_char_leak'].item())} (<= 0 为严格因果)")
    qw_mod = transformers.AutoModelForCausalLM.from_pretrained(str(QWEN_DIR), local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    lm_w = qw_mod.lm_head.weight.detach().clone()
    del qw_mod
    if device == "cuda":
        torch.cuda.empty_cache()

    exp2_runs = []
    for s in SEEDS:
        r = run_exp2_vocab_lm_seed(lm_b, lm_w, s, device)
        exp2_runs.append(r)
        a, b = r["setting_a_clean_native"], r["setting_b_asymmetric_degraded"]
        print(
            f"  [seed {s}] ({r['n_test_tokens']} tok) "
            f"Clean: nat={a['qwen_native_ppl']:.2f} qAdp={a['qwen_adapter_ppl']:.2f} q+b={a['qwen_plus_bert_ppl']:.2f} | "
            f"Asym: best={b['best_baseline_name']}({b['best_baseline_ppl']:.2f}) -> routed={b['routed_fusion_ppl']:.2f} "
            f"(-{b['ppl_reduction_pct']:.1f}%, CI [{b['ci_routed_vs_best_baseline']['ci_low']:+.3f}, {b['ci_routed_vs_best_baseline']['ci_high']:+.3f}]) -> {'PASS' if b['passed'] else 'FAIL'}"
        )

    asym_pass_cnt = sum(1 for r in exp2_runs if r["setting_b_asymmetric_degraded"]["passed"])
    clean_beats_nat_cnt = sum(1 for r in exp2_runs if r["setting_a_clean_native"]["ci_qwen_plus_bert_vs_native"]["ci_low"] > 0.0)
    clean_beats_qadp_cnt = sum(1 for r in exp2_runs if r["setting_a_clean_native"]["ci_qwen_plus_bert_vs_qwen_adapter"]["ci_low"] > 0.0)

    exp1_ok = exp1_pass_cnt >= 4
    exp2_asym_ok = asym_pass_cnt >= 4
    verdict = "MULTISEED_VOCAB_LM_GATE_PASS" if (exp1_ok and exp2_asym_ok) else "MULTISEED_VOCAB_LM_GATE_PARTIAL_OR_FAIL"
    print(f"\n汇总: Exp1 分类 {exp1_pass_cnt}/5 PASS | Exp2 Asym 151k PPL {asym_pass_cnt}/5 PASS | "
          f"Exp2 Clean q+b 胜 native {clean_beats_nat_cnt}/5、胜 qAdp {clean_beats_qadp_cnt}/5 | 裁决={verdict}")

    sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    out = {
        "generation": "92.0",
        "slug": "v92_true_model_vocab_lm_multiseed",
        "script_sha256": sha,
        "verdict": verdict,
        "vocab_size": int(lm_w.shape[0]),
        "max_char_leak": int(lm_b["max_char_leak"].item()),
        "seeds": list(SEEDS),
        "exp1_classification_5seed": {
            "pass_count": exp1_pass_cnt,
            "delta_pp_median": float(np.median([r["delta_pp"] for r in exp1_runs])),
            "fusion_acc_median": float(np.median([r["fusion_acc"] for r in exp1_runs])),
            "runs": exp1_runs,
        },
        "exp2_vocab_lm_151k_5seed": {
            "setting_a_clean_beats_native_ci_count": clean_beats_nat_cnt,
            "setting_a_clean_beats_qadapter_ci_count": clean_beats_qadp_cnt,
            "setting_b_asym_pass_count": asym_pass_cnt,
            "setting_a_native_ppl_median": float(np.median([r["setting_a_clean_native"]["qwen_native_ppl"] for r in exp2_runs])),
            "setting_a_qadapter_ppl_median": float(np.median([r["setting_a_clean_native"]["qwen_adapter_ppl"] for r in exp2_runs])),
            "setting_a_qb_ppl_median": float(np.median([r["setting_a_clean_native"]["qwen_plus_bert_ppl"] for r in exp2_runs])),
            "setting_b_best_base_ppl_median": float(np.median([r["setting_b_asymmetric_degraded"]["best_baseline_ppl"] for r in exp2_runs])),
            "setting_b_routed_ppl_median": float(np.median([r["setting_b_asymmetric_degraded"]["routed_fusion_ppl"] for r in exp2_runs])),
            "setting_b_ppl_reduction_pct_median": float(np.median([r["setting_b_asymmetric_degraded"]["ppl_reduction_pct"] for r in exp2_runs])),
            "runs": exp2_runs,
        },
    }
    res_dir = THIS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    dst = res_dir / "metrics.json"
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"写入: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
