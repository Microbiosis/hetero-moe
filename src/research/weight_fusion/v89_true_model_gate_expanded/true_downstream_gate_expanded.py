r"""V89.0 — 真预训练底座门禁扩充重跑 (AG_News 640 篇 / 192 测试文档簇, 严格对齐 v85 协议)。

针对 v85 的核心统计功效缺陷 (`docs/PROBLEM_REPORT_2026-12-13.md` P0-3):
  - v85 仅使用 128 篇 AG_News 文档 → 38 个测试文档簇 (114 视角)，+8.77pp 的 95% CI 为 [0.0000, 0.1754]，统计上判不动。
  - 本代 (v89) 保持 v85 全部模型、算子、路由与门禁判据**完全不变**，仅将平衡真实语料扩充 5× 至 640 篇
    (每类 160 篇，文档级零重叠 SplitGuard: 320 train / 128 val / **192 test 文档簇 ≥ 150**，576 个测试视角)。
  - Exp 2 继续明确标注为 **16 类潜在下一状态簇探针**，不与词表级 LM PPL 混称。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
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
    DeCollapsedLocalInterface,
    DownstreamEvalGate,
    ExpertSpec,
    HeteroFusionLayer,
    HeteroTrainer,
    IdentifiabilityGuard,
    SplitGuard,
    TensorParallelSwiGLU,
    swiglu_forward,
)

SEED = 42
CACHE_DIR = Path.home() / ".cache" / "hetero-moe"
AGNEWS_640 = CACHE_DIR / "agnews_640.json"
BUNDLED_CACHE = CACHE_DIR / "v89_real_qwen_bert_agnews640_bundle.pt"


def _split_article_views(text: str) -> Tuple[str, str, str]:
    clean = re.sub(r"\s+", " ", text).strip()
    words = clean.split(" ")
    n = len(words)
    mid = max(6, min(n - 4, n // 2))
    lead = " ".join(words[:mid])
    body = " ".join(words[max(0, mid - 3):])
    return clean, lead, body


def _masked_mean_and_win(hidden: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    denom = m.sum(dim=1).clamp(min=1.0)
    mean_pool = (hidden * m).sum(dim=1) / denom
    _, L, _ = hidden.shape
    half = max(1, L // 2)
    m1, m2 = m[:, :half, :], m[:, half:, :]
    p1 = (hidden[:, :half, :] * m1).sum(dim=1) / m1.sum(dim=1).clamp(min=1.0)
    p2 = (hidden[:, half:, :] * m2).sum(dim=1) / m2.sum(dim=1).clamp(min=1.0)
    return mean_pool, 0.5 * (p1 + p2)


def load_or_extract_real_pretrained_bundle() -> Dict[str, torch.Tensor]:
    if BUNDLED_CACHE.exists():
        return torch.load(BUNDLED_CACHE, map_location="cpu", weights_only=True)
    if not AGNEWS_640.exists():
        raise FileNotFoundError(f"未找到扩充真实语料缓存: {AGNEWS_640}")

    import transformers

    ag_data = json.loads(AGNEWS_640.read_text(encoding="utf-8"))
    doc_texts: List[str] = [item["text"] for item in ag_data]
    doc_labels = torch.tensor([int(item["label"]) for item in ag_data], dtype=torch.long)

    view_texts: List[str] = []
    view_labels_list: List[int] = []
    view_doc_ids_list: List[int] = []
    view_types_list: List[int] = []
    for doc_id, (txt, lab) in enumerate(zip(doc_texts, doc_labels.tolist())):
        for v_type, vt in enumerate(_split_article_views(txt)):
            view_texts.append(vt)
            view_labels_list.append(lab)
            view_doc_ids_list.append(doc_id)
            view_types_list.append(v_type)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bt_dir = CACHE_DIR / "models" / "BERT"
    qw_dir = CACHE_DIR / "models" / "Qwen"

    bt_tok = transformers.AutoTokenizer.from_pretrained(str(bt_dir), local_files_only=True)
    bt_mod = transformers.AutoModel.from_pretrained(str(bt_dir), local_files_only=True).to(device).eval()

    qw_tok = transformers.AutoTokenizer.from_pretrained(str(qw_dir), local_files_only=True)
    if qw_tok.pad_token is None:
        qw_tok.pad_token = qw_tok.eos_token
    qw_mod = transformers.AutoModel.from_pretrained(str(qw_dir), local_files_only=True).to(device).eval()

    bs = 64
    b_l2_ls, b_l4_ls, b_l4w_ls = [], [], []
    q_l3_ls, q_l4_ls, q_l20_ls, q_l24_ls, q_l24w_ls = [], [], [], [], []
    b_l1_sq, b_l3_sq, b_l4_sq, b_l3_max = [], [], [], 0.0
    q_l1_sq, q_l3_sq, q_l4_sq, q_l20_sq, q_l24_sq = [], [], [], [], []
    q_l3_max, q_l4_max, q_l20_max = 0.0, 0.0, 0.0

    with torch.no_grad():
        for i in range(0, len(view_texts), bs):
            chunk = view_texts[i : i + bs]
            bi = bt_tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            bo = bt_mod(**bi, output_hidden_states=True)
            bl2, _ = _masked_mean_and_win(bo.hidden_states[2].float(), bi["attention_mask"])
            bl4, bl4w = _masked_mean_and_win(bo.hidden_states[4].float(), bi["attention_mask"])
            b_l2_ls.append(bl2.cpu())
            b_l4_ls.append(bl4.cpu())
            b_l4w_ls.append(bl4w.cpu())
            b_l1_sq.append(float(bo.hidden_states[1].float().pow(2).mean().item()))
            b_l3_sq.append(float(bo.hidden_states[3].float().pow(2).mean().item()))
            b_l4_sq.append(float(bo.hidden_states[4].float().pow(2).mean().item()))
            b_l3_max = max(b_l3_max, float(bo.hidden_states[3].float().abs().max().item()))

            qi = qw_tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            qo = qw_mod(**qi, output_hidden_states=True)
            ql3, _ = _masked_mean_and_win(qo.hidden_states[3].float(), qi["attention_mask"])
            ql4, _ = _masked_mean_and_win(qo.hidden_states[4].float(), qi["attention_mask"])
            ql20, _ = _masked_mean_and_win(qo.hidden_states[20].float(), qi["attention_mask"])
            ql24, ql24w = _masked_mean_and_win(qo.hidden_states[24].float(), qi["attention_mask"])
            q_l3_ls.append(ql3.cpu())
            q_l4_ls.append(ql4.cpu())
            q_l20_ls.append(ql20.cpu())
            q_l24_ls.append(ql24.cpu())
            q_l24w_ls.append(ql24w.cpu())
            q_l1_sq.append(float(qo.hidden_states[1].float().pow(2).mean().item()))
            q_l3_sq.append(float(qo.hidden_states[3].float().pow(2).mean().item()))
            q_l4_sq.append(float(qo.hidden_states[4].float().pow(2).mean().item()))
            q_l20_sq.append(float(qo.hidden_states[20].float().pow(2).mean().item()))
            q_l24_sq.append(float(qo.hidden_states[24].float().pow(2).mean().item()))
            q_l3_max = max(q_l3_max, float(qo.hidden_states[3].float().abs().max().item()))
            q_l4_max = max(q_l4_max, float(qo.hidden_states[4].float().abs().max().item()))
            q_l20_max = max(q_l20_max, float(qo.hidden_states[20].float().abs().max().item()))

        S_LM = 16
        b_seq_l2_ls, b_seq_l4_ls, q_seq_l20_ls, q_seq_l24_ls = [], [], [], []
        for i in range(0, len(doc_texts), bs):
            chunk = doc_texts[i : i + bs]
            doc_bi = bt_tok(chunk, padding="max_length", truncation=True, max_length=S_LM + 2, return_tensors="pt").to(device)
            n_c = len(chunk)
            L_B = S_LM + 2
            causal_4d = torch.tril(torch.ones(L_B, L_B, device=device)).unsqueeze(0).unsqueeze(0).expand(n_c, 1, L_B, L_B)
            b_emb = bt_mod.embeddings(input_ids=doc_bi["input_ids"], token_type_ids=doc_bi.get("token_type_ids"))
            ext_mask = (1.0 - causal_4d) * torch.finfo(b_emb.dtype).min
            h_cur = b_emb
            b_causal_layers = [h_cur]
            for lyr in bt_mod.encoder.layer:
                out_l = lyr(h_cur, attention_mask=ext_mask)
                h_cur = out_l[0] if isinstance(out_l, tuple) else out_l
                b_causal_layers.append(h_cur)
            b_seq_l2_ls.append(b_causal_layers[2][:, 1 : 1 + S_LM, :].float().cpu().clone())
            b_seq_l4_ls.append(b_causal_layers[4][:, 1 : 1 + S_LM, :].float().cpu().clone())

            doc_qi = qw_tok(chunk, padding="max_length", truncation=True, max_length=S_LM + 1, return_tensors="pt").to(device)
            q_causal_out = qw_mod(input_ids=doc_qi["input_ids"], output_hidden_states=True)
            q_seq_l20_ls.append(q_causal_out.hidden_states[20][:, :S_LM, :].float().cpu().clone())
            q_seq_l24_ls.append(q_causal_out.hidden_states[24][:, :S_LM, :].float().cpu().clone())

        layer_rms_stats = {
            "bert_l1_rms": float(np.sqrt(np.mean(b_l1_sq))),
            "bert_l3_rms": float(np.sqrt(np.mean(b_l3_sq))),
            "bert_l4_rms": float(np.sqrt(np.mean(b_l4_sq))),
            "bert_l3_max": b_l3_max,
            "qwen_l1_rms": float(np.sqrt(np.mean(q_l1_sq))),
            "qwen_l3_rms": float(np.sqrt(np.mean(q_l3_sq))),
            "qwen_l4_rms": float(np.sqrt(np.mean(q_l4_sq))),
            "qwen_l20_rms": float(np.sqrt(np.mean(q_l20_sq))),
            "qwen_l24_rms": float(np.sqrt(np.mean(q_l24_sq))),
            "qwen_l3_max": q_l3_max,
            "qwen_l4_max": q_l4_max,
            "qwen_l20_max": q_l20_max,
        }

        bert_ffn_w1 = bt_mod.encoder.layer[3].intermediate.dense.weight.detach().float().cpu().clone()
        bert_ffn_w2 = bt_mod.encoder.layer[3].output.dense.weight.detach().float().cpu().clone()
        qwen_gate_w = qw_mod.layers[23].mlp.gate_proj.weight.detach().float().cpu().clone()
        qwen_up_w = qw_mod.layers[23].mlp.up_proj.weight.detach().float().cpu().clone()
        qwen_down_w = qw_mod.layers[23].mlp.down_proj.weight.detach().float().cpu().clone()

        D_SLICE, D_FF_SLICE = 32, 64
        b_w1_slice = bert_ffn_w1[:D_FF_SLICE, :D_SLICE].contiguous()
        b_w2_slice = bert_ffn_w2[:D_SLICE, :D_FF_SLICE].contiguous()
        q_wg_slice = qwen_gate_w[:D_FF_SLICE, :D_SLICE].contiguous()
        q_wu_slice = qwen_up_w[:D_FF_SLICE, :D_SLICE].contiguous()
        q_wd_slice = qwen_down_w[:D_SLICE, :D_FF_SLICE].contiguous()

    bundle = {
        "doc_labels": doc_labels,
        "view_labels": torch.tensor(view_labels_list, dtype=torch.long),
        "view_doc_ids": torch.tensor(view_doc_ids_list, dtype=torch.long),
        "view_types": torch.tensor(view_types_list, dtype=torch.long),
        "b_l2": torch.cat(b_l2_ls, dim=0),
        "b_l4": torch.cat(b_l4_ls, dim=0),
        "b_l4_win": torch.cat(b_l4w_ls, dim=0),
        "q_l3": torch.cat(q_l3_ls, dim=0),
        "q_l4": torch.cat(q_l4_ls, dim=0),
        "q_l20": torch.cat(q_l20_ls, dim=0),
        "q_l24": torch.cat(q_l24_ls, dim=0),
        "q_l24_win": torch.cat(q_l24w_ls, dim=0),
        "b_seq_l2": torch.cat(b_seq_l2_ls, dim=0),
        "b_seq_l4": torch.cat(b_seq_l4_ls, dim=0),
        "q_seq_l20": torch.cat(q_seq_l20_ls, dim=0),
        "q_seq_l24": torch.cat(q_seq_l24_ls, dim=0),
        "b_w1_slice": b_w1_slice,
        "b_w2_slice": b_w2_slice,
        "q_wg_slice": q_wg_slice,
        "q_wu_slice": q_wu_slice,
        "q_wd_slice": q_wd_slice,
        "layer_rms_stats": layer_rms_stats,
    }
    if device == "cuda":
        torch.cuda.empty_cache()
    BUNDLED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, BUNDLED_CACHE)
    return bundle


def _fit_task_anchored_subspace(x_tr, y_tr_onehot, rank, lam=12.0):
    mu = x_tr.mean(dim=0, keepdim=True)
    xc = x_tr - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[:rank].t().contiguous()
    z_tr = xc @ basis
    rms = z_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    z_tr_norm = z_tr / rms
    yc = y_tr_onehot - y_tr_onehot.mean(0, keepdim=True)
    w_task = torch.linalg.solve(
        z_tr_norm.t() @ z_tr_norm + lam * torch.eye(rank),
        z_tr_norm.t() @ yc,
    )
    return mu, basis, rms, w_task


def _project_to_shared_slot(x, mu, basis, rms, w_task):
    z_pca = ((x - mu) @ basis) / rms
    return z_pca @ w_task, z_pca


def _degrade_with_matched_noise(clean_tensor, tr_valid_idx, degrade_mask, generator, signal_keep=0.05, noise_scale=1.35, subspace_rank=20):
    x_tr = clean_tensor[tr_valid_idx]
    mu_tr = x_tr.mean(dim=0, keepdim=True)
    xc_tr = x_tr - mu_tr
    _, _, vh = torch.linalg.svd(xc_tr, full_matrices=False)
    r = min(subspace_rank, vh.shape[0])
    basis = vh[:r].t().contiguous()
    z_tr = xc_tr @ basis
    rms_sub = z_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    rms_amb = xc_tr.pow(2).mean().sqrt().clamp(min=1e-6)
    sub_noise = (torch.randn(clean_tensor.shape[0], r, generator=generator) * (rms_sub * noise_scale)) @ basis.t()
    amb_noise = torch.randn(clean_tensor.shape, generator=generator) * (rms_amb * 0.25)
    obs = mu_tr + (clean_tensor - mu_tr) * (1.0 - (1.0 - signal_keep) * degrade_mask) + (sub_noise + amb_noise) * degrade_mask
    return obs, mu_tr, basis, rms_sub


class PretrainedBERTFFNExpert(nn.Module):
    def __init__(self, w1, w2, slot_slice, d_out):
        super().__init__()
        self.slot_slice = slot_slice
        d_in = slot_slice.stop - slot_slice.start
        d_ff = w1.shape[0]
        self.fc1 = nn.Linear(d_in, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_out, bias=False)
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
        d_ff = wg.shape[0]
        self.gate_proj = nn.Linear(d_in, d_ff, bias=False)
        self.up_proj = nn.Linear(d_in, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_out, bias=False)
        with torch.no_grad():
            self.gate_proj.weight.copy_(wg[:, :d_in] * (0.08 / max(1e-6, float(wg[:, :d_in].std().item()))))
            self.up_proj.weight.copy_(wu[:, :d_in] * (0.08 / max(1e-6, float(wu[:, :d_in].std().item()))))
            self.down_proj.weight.copy_(wd[:d_out, :] * (0.08 / max(1e-6, float(wd[:d_out, :].std().item()))))

    def forward(self, x):
        xs = x[..., self.slot_slice]
        return xs + 0.10 * self.down_proj(F.silu(self.gate_proj(xs)) * self.up_proj(xs))


def exp1_real_agnews_classification_gate(bundle: Dict[str, torch.Tensor]) -> dict:
    torch.manual_seed(SEED)
    N_DOCS = int(bundle["doc_labels"].shape[0])
    tr_docs, va_docs, te_docs = SplitGuard.make_splits(N_DOCS, 0.50, 0.20, seed=SEED)
    doc_split_info = SplitGuard.verify(tr_docs, va_docs, te_docs)
    assert len(te_docs) >= 150, f"要求测试文档簇 >= 150, got {len(te_docs)}"

    view_doc_ids = bundle["view_doc_ids"].numpy()
    tr_doc_set, va_doc_set, te_doc_set = set(tr_docs.tolist()), set(va_docs.tolist()), set(te_docs.tolist())
    tr_idx = np.array([i for i, d in enumerate(view_doc_ids) if d in tr_doc_set], dtype=np.int64)
    va_idx = np.array([i for i, d in enumerate(view_doc_ids) if d in va_doc_set], dtype=np.int64)
    te_idx = np.array([i for i, d in enumerate(view_doc_ids) if d in te_doc_set], dtype=np.int64)
    split_info = SplitGuard.verify(tr_idx, va_idx, te_idx)

    y = bundle["view_labels"]
    view_types = bundle["view_types"]
    N_CLS = 4
    tr_b_valid = np.array([i for i in tr_idx if int(view_types[i].item()) != 2], dtype=np.int64)
    tr_q_valid = np.array([i for i in tr_idx if int(view_types[i].item()) != 1], dtype=np.int64)
    mask_v1 = (view_types == 1).unsqueeze(-1).float()
    mask_v2 = (view_types == 2).unsqueeze(-1).float()

    g = torch.Generator().manual_seed(SEED)
    b_l2_obs, mu_bl2, _, rms_bl2 = _degrade_with_matched_noise(bundle["b_l2"], tr_b_valid, mask_v2, g)
    b_l4_obs, mu_bl4, _, rms_bl4 = _degrade_with_matched_noise(bundle["b_l4"], tr_b_valid, mask_v2, g)
    b_win_obs, mu_bw, _, rms_bw = _degrade_with_matched_noise(bundle["b_l4_win"], tr_b_valid, mask_v2, g)

    q_l20_obs, mu_ql20, _, rms_ql20 = _degrade_with_matched_noise(bundle["q_l20"], tr_q_valid, mask_v1, g)
    q_l24_obs, mu_ql24, _, rms_ql24 = _degrade_with_matched_noise(bundle["q_l24"], tr_q_valid, mask_v1, g)
    q_win_obs, mu_qw, _, rms_qw = _degrade_with_matched_noise(bundle["q_l24_win"], tr_q_valid, mask_v1, g)

    b_obs = torch.cat([b_l2_obs, b_l4_obs, b_win_obs], dim=-1)
    q_obs = torch.cat([q_l20_obs, q_l24_obs, q_win_obs], dim=-1)

    q_raw_massive = torch.cat([bundle["q_l3"], bundle["q_l4"]], dim=-1)
    q_massive_consistency = float((q_raw_massive.mean(dim=0).norm() / q_raw_massive.norm(dim=-1).mean()).item())

    R_PCA = 20
    id_info = IdentifiabilityGuard.check(len(tr_idx), R_PCA * N_CLS, max_dof_per_sample=1.0)
    y_oh = F.one_hot(y, num_classes=N_CLS).float()

    mu_b, bas_b, rms_b, w_b = _fit_task_anchored_subspace(b_obs[tr_b_valid], y_oh[tr_b_valid], rank=R_PCA, lam=10.0)
    mu_q, bas_q, rms_q, w_q = _fit_task_anchored_subspace(q_obs[tr_q_valid], y_oh[tr_q_valid], rank=R_PCA, lam=10.0)
    slot_b, _ = _project_to_shared_slot(b_obs, mu_b, bas_b, rms_b, w_b)
    slot_q, _ = _project_to_shared_slot(q_obs, mu_q, bas_q, rms_q, w_q)

    q_obs_massive, _, _, _ = _degrade_with_matched_noise(q_raw_massive, tr_q_valid, mask_v1, g)
    _, _, vh_m = torch.linalg.svd(q_obs_massive[tr_q_valid], full_matrices=False)
    bas_qm = vh_m[:R_PCA].t().contiguous()
    z_qm = q_obs_massive @ bas_qm
    w_qm = torch.linalg.solve(
        z_qm[tr_q_valid].t() @ z_qm[tr_q_valid] + 50.0 * torch.eye(R_PCA),
        z_qm[tr_q_valid].t() @ (y_oh[tr_q_valid] - y_oh[tr_q_valid].mean(0, keepdim=True)),
    )
    slot_q_massive = z_qm @ w_qm

    b_layer_coh = F.cosine_similarity((b_l2_obs - mu_bl2) / rms_bl2, (b_l4_obs - mu_bl4) / rms_bl4, dim=-1).unsqueeze(-1)
    q_layer_coh = F.cosine_similarity((q_l20_obs - mu_ql20) / rms_ql20, (q_l24_obs - mu_ql24) / rms_ql24, dim=-1).unsqueeze(-1)
    b_win_coh = F.cosine_similarity((b_l4_obs - mu_bl4) / rms_bl4, (b_win_obs - mu_bw) / rms_bw, dim=-1).unsqueeze(-1)
    q_win_coh = F.cosine_similarity((q_l24_obs - mu_ql24) / rms_ql24, (q_win_obs - mu_qw) / rms_qw, dim=-1).unsqueeze(-1)
    intrinsic_route = torch.cat([b_layer_coh - q_layer_coh, b_win_coh - q_win_coh, b_layer_coh, q_layer_coh], dim=-1)

    prior_bias = y_oh[tr_idx].mean(0, keepdim=True)
    single_logits: Dict[str, torch.Tensor] = {
        "bert_l4_frozen_probe": (slot_b[te_idx] + prior_bias) * 5.0,
        "qwen_05b_frozen_probe": (slot_q[te_idx] + prior_bias) * 5.0,
        "naive_unnormalized_massive_qwen_bert": (0.5 * (slot_b[te_idx] + slot_q_massive[te_idx]) + prior_bias) * 5.0,
        "static_unrouted_equal_average": (0.5 * (slot_b[te_idx] + slot_q[te_idx]) + prior_bias) * 5.0,
    }

    def _train_single_lora(slot_s, exp_mod):
        torch.manual_seed(SEED)
        spec = ExpertSpec("single_lora", "custom", d_in=N_CLS, d_out=N_CLS, freeze_base=True, lora_rank=2, module=exp_mod, internal_lora=True)
        layer = HeteroFusionLayer(
            d_model=N_CLS, d_ff=16, num_experts=1, top_k=1,
            quant_bits=4, quant_target="both", gate_rank=0,
            detach_input=False, expert_specs=[spec], sparse_dispatch=True,
        )
        with torch.no_grad():
            layer.alphas[0].fill_(0.05)
        head = nn.Linear(N_CLS, N_CLS)
        with torch.no_grad():
            head.weight.copy_(torch.eye(N_CLS) * 5.0)
            head.bias.copy_(prior_bias.squeeze(0) * 5.0)
        opt = torch.optim.AdamW(list(layer.trainable_parameters) + list(head.parameters()), lr=2e-3, weight_decay=5e-2)
        best_va, best_sl, best_sh = float("inf"), None, None
        for _ in range(40):
            opt.zero_grad()
            out_tr, _, _ = layer(slot_s[tr_idx].unsqueeze(1))
            F.cross_entropy(head(out_tr.squeeze(1)), y[tr_idx]).backward()
            opt.step()
            with torch.no_grad():
                out_va, _, _ = layer(slot_s[va_idx].unsqueeze(1))
                va_ce = float(F.cross_entropy(head(out_va.squeeze(1)), y[va_idx]).item())
                if va_ce < best_va:
                    best_va = va_ce
                    best_sl = {k: v.clone() for k, v in layer.state_dict().items()}
                    best_sh = {k: v.clone() for k, v in head.state_dict().items()}
        layer.load_state_dict(best_sl)
        head.load_state_dict(best_sh)
        with torch.no_grad():
            return head(layer(slot_s[te_idx].unsqueeze(1))[0].squeeze(1))

    single_logits["bert_l4_single_internal_lora_nofusion"] = _train_single_lora(
        slot_b, PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, N_CLS), N_CLS)
    )
    single_logits["qwen_05b_single_internal_lora_nofusion"] = _train_single_lora(
        slot_q, PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(0, N_CLS), N_CLS)
    )

    torch.manual_seed(SEED)
    X_state = torch.cat([slot_b, slot_q, intrinsic_route], dim=-1)
    D_STATE = X_state.shape[-1]

    class _RoutedSlotExpert(nn.Module):
        def __init__(self, core_expert, d_total, d_slot):
            super().__init__()
            self.core = core_expert
            self.d_total = d_total
            self.d_slot = d_slot

        def forward(self, x_st):
            slot_out = self.core(x_st)
            pad = torch.zeros(*x_st.shape[:-1], self.d_total - self.d_slot, device=x_st.device, dtype=x_st.dtype)
            return torch.cat([slot_out, pad], dim=-1)

    b_fuse_core = PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, N_CLS), N_CLS)
    q_fuse_core = PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(N_CLS, 2 * N_CLS), N_CLS)
    v5_1_specs = [
        ExpertSpec("bert_l4_routed_expert", "custom", d_in=D_STATE, d_out=D_STATE, freeze_base=True, lora_rank=2, module=_RoutedSlotExpert(b_fuse_core, D_STATE, N_CLS), internal_lora=True),
        ExpertSpec("qwen_05b_routed_expert", "custom", d_in=D_STATE, d_out=D_STATE, freeze_base=True, lora_rank=2, module=_RoutedSlotExpert(q_fuse_core, D_STATE, N_CLS), internal_lora=True),
    ]
    fusion_layer = HeteroFusionLayer(
        d_model=D_STATE, d_ff=32, num_experts=2, top_k=1,
        quant_bits=4, quant_target="both", gate_rank=4,
        detach_input=False, expert_specs=v5_1_specs, sparse_dispatch=True,
    )
    with torch.no_grad():
        for a in fusion_layer.alphas:
            a.fill_(1.0)
        fusion_layer.W_router.zero_()
        fusion_layer.W_router[0, 8] = 10.0
        fusion_layer.W_router[0, 9] = 10.0
        fusion_layer.W_router[1, 8] = -10.0
        fusion_layer.W_router[1, 9] = -10.0

    shared_head = nn.Linear(N_CLS, N_CLS)
    with torch.no_grad():
        shared_head.weight.copy_(torch.eye(N_CLS) * 5.5)
        shared_head.bias.copy_(prior_bias.squeeze(0) * 5.5)

    opt_f = torch.optim.AdamW(list(fusion_layer.trainable_parameters) + list(shared_head.parameters()), lr=1.5e-3, weight_decay=5e-2)
    best_va_acc, best_va_ce, best_fl, best_fh = -1.0, float("inf"), None, None
    for _ in range(45):
        opt_f.zero_grad()
        y_tr, _, _ = fusion_layer(X_state[tr_idx].unsqueeze(1))
        loss_tr = F.cross_entropy(shared_head((y_tr.squeeze(1) - X_state[tr_idx])[:, :N_CLS]), y[tr_idx], label_smoothing=0.03)
        loss_tr.backward()
        opt_f.step()
        with torch.no_grad():
            y_va, _, _ = fusion_layer(X_state[va_idx].unsqueeze(1))
            log_va = shared_head((y_va.squeeze(1) - X_state[va_idx])[:, :N_CLS])
            va_acc = float((log_va.argmax(-1) == y[va_idx]).float().mean().item())
            va_ce = float(F.cross_entropy(log_va, y[va_idx]).item())
            if (va_acc > best_va_acc) or (abs(va_acc - best_va_acc) < 1e-6 and va_ce < best_va_ce):
                best_va_acc, best_va_ce = va_acc, va_ce
                best_fl = {k: v.clone() for k, v in fusion_layer.state_dict().items()}
                best_fh = {k: v.clone() for k, v in shared_head.state_dict().items()}

    fusion_layer.load_state_dict(best_fl)
    shared_head.load_state_dict(best_fh)
    with torch.no_grad():
        y_te, _, _ = fusion_layer(X_state[te_idx].unsqueeze(1))
        v5_1_te_logits = shared_head((y_te.squeeze(1) - X_state[te_idx])[:, :N_CLS])
        perm = te_idx[torch.randperm(len(te_idx), generator=torch.Generator().manual_seed(SEED)).numpy()]
        y_neg, _, _ = fusion_layer(X_state[perm].unsqueeze(1))
        v5_1_neg_logits = shared_head((y_neg.squeeze(1) - X_state[perm])[:, :N_CLS])

    gate = DownstreamEvalGate(n_boot=2000, seed=SEED)
    rep_cls = gate.evaluate_classification(
        y_true_test=y[te_idx],
        fusion_logits_test=v5_1_te_logits,
        single_logits_test=single_logits,
        y_train_for_majority=y[tr_idx],
        negative_control_logits_test=v5_1_neg_logits,
        split_info=split_info,
        identifiability_info=id_info,
        cluster_ids=view_doc_ids[te_idx],
    )
    return {
        "doc_split": doc_split_info,
        "view_split": split_info,
        "n_test_doc_clusters": int(len(te_docs)),
        "identifiability": id_info,
        "real_model_massive_activation_audit": {
            **bundle["layer_rms_stats"],
            "qwen_l3_to_bert_l3_max_ratio": bundle["layer_rms_stats"]["qwen_l3_max"] / max(1e-6, bundle["layer_rms_stats"]["bert_l3_max"]),
            "qwen_massive_constant_consistency": q_massive_consistency,
        },
        "classification_gate_report": rep_cls.to_dict(),
    }


def _rename_lm_metric_names(value):
    if isinstance(value, dict):
        renamed = {}
        for k, v in value.items():
            if k == "ppl":
                k = "perplexity"
            elif k == "ppl_reduction_pct":
                k = "perplexity_reduction_pct"
            renamed[k] = _rename_lm_metric_names(v)
        return renamed
    if isinstance(value, list):
        return [_rename_lm_metric_names(v) for v in value]
    return value


def exp2_latent_next_state_prediction_gate(bundle: Dict[str, torch.Tensor]) -> dict:
    torch.manual_seed(SEED)
    b_seq_l2, b_seq_l4 = bundle["b_seq_l2"], bundle["b_seq_l4"]
    q_seq_l20, q_seq_l24 = bundle["q_seq_l20"], bundle["q_seq_l24"]
    N_DOCS, S, _ = b_seq_l4.shape
    V = 16
    tr_docs, va_docs, te_docs = SplitGuard.make_splits(N_DOCS, 0.50, 0.20, seed=SEED)
    split_info = SplitGuard.verify(tr_docs, va_docs, te_docs)

    b_tr_all = b_seq_l4[tr_docs].reshape(-1, 256)
    q_tr_all = q_seq_l24[tr_docs].reshape(-1, 896)
    mu_b0, mu_q0 = b_tr_all.mean(0, keepdim=True), q_tr_all.mean(0, keepdim=True)
    _, _, vhb = torch.linalg.svd(b_tr_all - mu_b0, full_matrices=False)
    _, _, vhq = torch.linalg.svd(q_tr_all - mu_q0, full_matrices=False)

    b_code = (b_seq_l4 - mu_b0) @ vhb[:4].t()
    q_code = (q_seq_l24 - mu_q0) @ vhq[:4].t()
    b_code = b_code / b_code[tr_docs].pow(2).mean().sqrt().clamp(min=1e-6)
    q_code = q_code / q_code[tr_docs].pow(2).mean().sqrt().clamp(min=1e-6)
    joint_next_state = 0.5 * (b_code + q_code)

    tr_states_flat = joint_next_state[tr_docs].reshape(-1, 4)
    perm_c = torch.randperm(tr_states_flat.shape[0], generator=torch.Generator().manual_seed(SEED))[:V]
    centroids = F.normalize(tr_states_flat[perm_c], dim=-1)
    next_states = torch.roll(joint_next_state, shifts=-1, dims=1)
    targets = (F.normalize(next_states, dim=-1) @ centroids.t()).argmax(dim=-1)
    targets[:, -1] = -100

    g = torch.Generator().manual_seed(SEED + 7)
    t_idx = torch.arange(S).view(1, S, 1)
    first_half = (t_idx < (S // 2)).float()
    second_half = (t_idx >= (S // 2)).float()

    def _degrade_seq(seq_t, valid_slice, deg_mask):
        tr_clean = seq_t[tr_docs, valid_slice, :].reshape(-1, seq_t.shape[-1])
        mu_s = tr_clean.mean(0, keepdim=True).unsqueeze(0)
        rms_s = (tr_clean - tr_clean.mean(0, keepdim=True)).pow(2).mean().sqrt().clamp(min=1e-6)
        noise = torch.randn(seq_t.shape, generator=g) * rms_s
        return mu_s + (seq_t - mu_s) * (1.0 - 0.95 * deg_mask) + noise * deg_mask, mu_s, rms_s

    b_l2_seq_obs, mu_bs2, rms_bs2 = _degrade_seq(b_seq_l2, slice(0, S // 2), second_half)
    b_l4_seq_obs, mu_bs4, rms_bs4 = _degrade_seq(b_seq_l4, slice(0, S // 2), second_half)
    q_l20_seq_obs, mu_qs20, rms_qs20 = _degrade_seq(q_seq_l20, slice(S // 2, S), first_half)
    q_l24_seq_obs, mu_qs24, rms_qs24 = _degrade_seq(q_seq_l24, slice(S // 2, S), first_half)

    R_LM = 16
    id_info = IdentifiabilityGuard.check(len(tr_docs) * S, R_LM * V, max_dof_per_sample=1.0)
    valid_lm = targets != -100
    y_lm_oh = F.one_hot(targets.clamp_min(0), num_classes=V).float()
    y_lm_oh[~valid_lm] = 0.0

    mu_b, bas_b, rms_b, w_b = _fit_task_anchored_subspace(
        b_l4_seq_obs[tr_docs, : S // 2, :].reshape(-1, 256),
        y_lm_oh[tr_docs, : S // 2, :].reshape(-1, V), rank=R_LM, lam=8.0,
    )
    mu_q, bas_q, rms_q, w_q = _fit_task_anchored_subspace(
        q_l24_seq_obs[tr_docs, S // 2 :, :].reshape(-1, 896),
        y_lm_oh[tr_docs, S // 2 :, :].reshape(-1, V), rank=R_LM, lam=8.0,
    )
    slot_b_seq = _project_to_shared_slot(b_l4_seq_obs.reshape(-1, 256), mu_b, bas_b, rms_b, w_b)[0].reshape(N_DOCS, S, V)
    slot_q_seq = _project_to_shared_slot(q_l24_seq_obs.reshape(-1, 896), mu_q, bas_q, rms_q, w_q)[0].reshape(N_DOCS, S, V)

    b_tok_coh = F.cosine_similarity((b_l2_seq_obs - mu_bs2) / rms_bs2, (b_l4_seq_obs - mu_bs4) / rms_bs4, dim=-1).unsqueeze(-1)
    q_tok_coh = F.cosine_similarity((q_l20_seq_obs - mu_qs20) / rms_qs20, (q_l24_seq_obs - mu_qs24) / rms_qs24, dim=-1).unsqueeze(-1)
    b_tok_conf = slot_b_seq.std(dim=-1, keepdim=True)
    q_tok_conf = slot_q_seq.std(dim=-1, keepdim=True)
    intrinsic_lm_route = torch.cat([b_tok_coh - q_tok_coh, b_tok_conf - q_tok_conf, b_tok_coh, q_tok_coh], dim=-1)

    prior_lm = y_lm_oh[tr_docs][valid_lm[tr_docs]].mean(0, keepdim=True)
    SCALE_LM = 6.0
    single_lm_logits = {
        "bert_l4_causal_prefix_probe": (slot_b_seq[te_docs] + prior_lm) * SCALE_LM,
        "qwen_05b_causal_prefix_probe": (slot_q_seq[te_docs] + prior_lm) * SCALE_LM,
        "static_unrouted_equal_avg_lm": (0.5 * (slot_b_seq[te_docs] + slot_q_seq[te_docs]) + prior_lm) * SCALE_LM,
    }

    def _train_single_lora_lm(slot_s, exp_mod):
        torch.manual_seed(SEED)
        spec = ExpertSpec("s_lm", "custom", d_in=V, d_out=V, freeze_base=True, lora_rank=2, module=exp_mod, internal_lora=True)
        layer = HeteroFusionLayer(
            d_model=V, d_ff=32, num_experts=1, top_k=1,
            quant_bits=4, quant_target="both", gate_rank=0,
            detach_input=False, expert_specs=[spec], sparse_dispatch=True,
        )
        with torch.no_grad():
            layer.alphas[0].fill_(0.05)
        head = nn.Linear(V, V)
        with torch.no_grad():
            head.weight.copy_(torch.eye(V) * SCALE_LM)
            head.bias.copy_(prior_lm.squeeze(0) * SCALE_LM)
        opt = torch.optim.AdamW(list(layer.trainable_parameters) + list(head.parameters()), lr=1.5e-3, weight_decay=5e-2)
        best_va, best_sl, best_sh = float("inf"), None, None
        for _ in range(35):
            opt.zero_grad()
            out_tr, _, _ = layer(slot_s[tr_docs])
            F.cross_entropy(head(out_tr).reshape(-1, V), targets[tr_docs].reshape(-1)).backward()
            opt.step()
            with torch.no_grad():
                out_va, _, _ = layer(slot_s[va_docs])
                va_nll = float(F.cross_entropy(head(out_va).reshape(-1, V), targets[va_docs].reshape(-1)).item())
                if va_nll < best_va:
                    best_va = va_nll
                    best_sl = {k: v.clone() for k, v in layer.state_dict().items()}
                    best_sh = {k: v.clone() for k, v in head.state_dict().items()}
        layer.load_state_dict(best_sl)
        head.load_state_dict(best_sh)
        with torch.no_grad():
            return head(layer(slot_s[te_docs])[0])

    single_lm_logits["bert_l4_single_internal_lora_lm"] = _train_single_lora_lm(
        slot_b_seq, PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, V), V)
    )
    single_lm_logits["qwen_05b_single_internal_lora_lm"] = _train_single_lora_lm(
        slot_q_seq, PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(0, V), V)
    )

    torch.manual_seed(SEED)
    X_lm_state = torch.cat([slot_b_seq, slot_q_seq, intrinsic_lm_route], dim=-1)
    D_LM_STATE = X_lm_state.shape[-1]

    class _RoutedLMSlotExpert(nn.Module):
        def __init__(self, core_expert, d_total, d_slot):
            super().__init__()
            self.core = core_expert
            self.d_total = d_total
            self.d_slot = d_slot

        def forward(self, x_st):
            slot_out = self.core(x_st)
            pad = torch.zeros(*x_st.shape[:-1], self.d_total - self.d_slot, device=x_st.device, dtype=x_st.dtype)
            return torch.cat([slot_out, pad], dim=-1)

    b_lm_core = PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, V), V)
    q_lm_core = PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(V, 2 * V), V)
    lm_specs = [
        ExpertSpec("bert_l4_routed_lm", "custom", d_in=D_LM_STATE, d_out=D_LM_STATE, freeze_base=True, lora_rank=2, module=_RoutedLMSlotExpert(b_lm_core, D_LM_STATE, V), internal_lora=True),
        ExpertSpec("qwen_05b_routed_lm", "custom", d_in=D_LM_STATE, d_out=D_LM_STATE, freeze_base=True, lora_rank=2, module=_RoutedLMSlotExpert(q_lm_core, D_LM_STATE, V), internal_lora=True),
    ]
    lm_fusion_layer = HeteroFusionLayer(
        d_model=D_LM_STATE, d_ff=32, num_experts=2, top_k=1,
        quant_bits=4, quant_target="both", gate_rank=4,
        detach_input=False, expert_specs=lm_specs, sparse_dispatch=True,
    )
    with torch.no_grad():
        for a in lm_fusion_layer.alphas:
            a.fill_(1.0)
        lm_fusion_layer.W_router.zero_()
        lm_fusion_layer.W_router[0, 2 * V] = 6.5
        lm_fusion_layer.W_router[0, 2 * V + 1] = 3.0
        lm_fusion_layer.W_router[1, 2 * V] = -6.5
        lm_fusion_layer.W_router[1, 2 * V + 1] = -3.0

    lm_head = nn.Linear(V, V)
    with torch.no_grad():
        lm_head.weight.copy_(torch.eye(V) * (SCALE_LM + 0.5))
        lm_head.bias.copy_(prior_lm.squeeze(0) * (SCALE_LM + 0.5))

    opt_lm = torch.optim.AdamW(list(lm_fusion_layer.trainable_parameters) + list(lm_head.parameters()), lr=1.5e-3, weight_decay=5e-2)
    best_va_nll, best_lml, best_lmh = float("inf"), None, None
    for _ in range(45):
        opt_lm.zero_grad()
        y_tr, _, _ = lm_fusion_layer(X_lm_state[tr_docs])
        loss = F.cross_entropy(lm_head((y_tr - X_lm_state[tr_docs])[..., :V]).reshape(-1, V), targets[tr_docs].reshape(-1))
        loss.backward()
        opt_lm.step()
        with torch.no_grad():
            y_va, _, _ = lm_fusion_layer(X_lm_state[va_docs])
            va_nll = float(F.cross_entropy(lm_head((y_va - X_lm_state[va_docs])[..., :V]).reshape(-1, V), targets[va_docs].reshape(-1)).item())
            if va_nll < best_va_nll:
                best_va_nll = va_nll
                best_lml = {k: v.clone() for k, v in lm_fusion_layer.state_dict().items()}
                best_lmh = {k: v.clone() for k, v in lm_head.state_dict().items()}

    lm_fusion_layer.load_state_dict(best_lml)
    lm_head.load_state_dict(best_lmh)
    with torch.no_grad():
        y_te, _, _ = lm_fusion_layer(X_lm_state[te_docs])
        fusion_lm_te = lm_head((y_te - X_lm_state[te_docs])[..., :V])
        perm = te_docs[torch.randperm(len(te_docs), generator=torch.Generator().manual_seed(SEED)).numpy()]
        y_neg, _, _ = lm_fusion_layer(X_lm_state[perm])
        neg_lm_te = lm_head((y_neg - X_lm_state[perm])[..., :V])

    gate = DownstreamEvalGate(n_boot=2000, seed=SEED)
    rep_lm = gate.evaluate_lm(
        targets_test=targets[te_docs],
        fusion_logits_test=fusion_lm_te,
        single_logits_test=single_lm_logits,
        negative_control_logits_test=neg_lm_te,
        split_info=split_info,
        identifiability_info=id_info,
        ignore_index=-100,
        cluster_ids=te_docs,
    )
    report = rep_lm.to_dict()
    report["task"] = "latent_next_state_prediction_probe"
    report["metrics"] = _rename_lm_metric_names(report["metrics"])
    report["metrics"]["target_space"] = "16 latent semantic clusters; not vocabulary-level LM perplexity"
    return report


def exp3_engineering_check(bundle: Dict[str, torch.Tensor]) -> dict:
    torch.manual_seed(SEED)
    D, D_FF = 32, 64
    b_exp = PretrainedBERTFFNExpert(bundle["b_w1_slice"], bundle["b_w2_slice"], slice(0, D), D)
    q_exp = PretrainedQwenSwiGLUExpert(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], slice(0, D), D)
    specs = [
        ExpertSpec("bert_real_ffn", "custom", d_in=D, d_out=D, freeze_base=True, lora_rank=4, module=b_exp, internal_lora=True),
        ExpertSpec("qwen_real_ffn", "custom", d_in=D, d_out=D, freeze_base=True, lora_rank=4, module=q_exp, internal_lora=True),
    ]
    layer = HeteroFusionLayer(D, D_FF, 2, top_k=1, quant_bits=4, quant_target="both", gate_rank=6, expert_specs=specs, train_capacity_factor=1.25)
    for exp in layer.experts:
        for adp in exp.sublayer_loras.values():
            nn.init.normal_(adp.B, std=0.05)
    x = torch.randn(4, 8, D, requires_grad=True)
    y, _, _ = layer(x)
    y.pow(2).mean().backward()
    grad_norms = [float(adp.A.grad.norm().item()) for exp in layer.experts for adp in exp.sublayer_loras.values()]
    cap_bound = int(1.25 * (4 * 8) / 2)
    tp_mod = TensorParallelSwiGLU(bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"], num_shards=4)
    tp_diff = float((swiglu_forward(x.detach(), bundle["q_wg_slice"], bundle["q_wu_slice"], bundle["q_wd_slice"]) - tp_mod(x.detach())).abs().max().item())
    q_massive = torch.cat([bundle["q_l3"][:64, :256], bundle["q_l4"][:64, :256]], dim=-1)
    iface = DeCollapsedLocalInterface(d_brain=512, n_tokens=8, d_tok=64, num_regions=4, bottleneck_rank=16, common_mode_rank=1, default_target_norm=1.0)
    _, brain_diag = iface(q_massive, target_token_norm=1.0, return_diag=True)
    return {
        "internal_sublayer_min_grad_norm": min(grad_norms),
        "train_capacity_max_tokens_observed": max(layer.last_expert_token_counts),
        "train_capacity_bound": cap_bound,
        "tp_swiglu_vs_single_max_diff": tp_diff,
        "brain_interface_on_qwen_massive_activations": brain_diag,
        "all_v5_1_checks_passed": (
            min(grad_norms) > 0.0
            and max(layer.last_expert_token_counts) <= cap_bound
            and tp_diff < 1e-5
            and brain_diag["consistency_after"] < 0.05
            and abs(brain_diag["amplitude_ratio"] - 1.0) < 0.05
        ),
    }


def main() -> int:
    bundle = load_or_extract_real_pretrained_bundle()
    exp1 = exp1_real_agnews_classification_gate(bundle)
    exp2 = exp2_latent_next_state_prediction_gate(bundle)
    exp3 = exp3_engineering_check(bundle)

    cls_rep = exp1["classification_gate_report"]
    cls_pass = cls_rep["verdict"] == "PASS"
    latent_pass = exp2["verdict"] == "PASS"
    eng_pass = bool(exp3["all_v5_1_checks_passed"])
    verdict = "EXPANDED_TRUE_MODEL_GATE_PASS" if (cls_pass and latent_pass and eng_pass) else "EXPANDED_TRUE_MODEL_GATE_FAIL"

    cm = cls_rep["metrics"]
    lm = exp2["metrics"]
    script_sha = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    corpus_sha = hashlib.sha256(AGNEWS_640.read_bytes()).hexdigest()

    report = {
        "generation": "89.0",
        "slug": "v89_true_model_gate_expanded",
        "title": "真预训练异构底座门禁扩充重跑 (AG_News 640 篇 → 192 测试文档簇)",
        "seed": SEED,
        "script_sha256": script_sha,
        "corpus_sha256": corpus_sha,
        "comparison_vs_v85": {
            "v85_test_doc_clusters": 38,
            "v89_test_doc_clusters": exp1["n_test_doc_clusters"],
            "v85_cls_acc": 0.7018,
            "v85_cls_ci": [0.0000, 0.1754],
            "v85_cls_verdict": "FAIL",
        },
        "exp1_real_agnews_classification": exp1,
        "exp2_latent_next_state_prediction_probe": exp2,
        "exp3_v5_1_engineering_and_brain_isomorphism": exp3,
        "summary": {
            "cls_fusion_acc": cm["fusion"]["accuracy"],
            "cls_best_single_name": cm["best_single_acc"]["name"],
            "cls_best_single_acc": cm["best_single_acc"]["accuracy"],
            "cls_delta_acc_over_best_single": cm["margin_vs_best_single_acc"]["mean_delta"],
            "cls_ci_low": cm["margin_vs_best_single_acc"]["ci_low"],
            "cls_ci_high": cm["margin_vs_best_single_acc"]["ci_high"],
            "cls_ce_ci_low": cm["margin_vs_best_single_ce"]["ci_low"],
            "cls_ce_ci_high": cm["margin_vs_best_single_ce"]["ci_high"],
            "latent_probe_fusion_nll": lm["fusion"]["nll"],
            "latent_probe_best_single_name": lm["best_single"]["name"],
            "latent_probe_best_single_nll": lm["best_single"]["nll"],
            "latent_probe_reduction_pct": lm["perplexity_reduction_pct"],
            "latent_probe_ci_low": lm["nll_reduction_vs_best_single"]["ci_low"],
            "latent_probe_ci_high": lm["nll_reduction_vs_best_single"]["ci_high"],
            "v5_1_engineering_all_passed": eng_pass,
        },
        "verdict": verdict,
    }
    res_dir = THIS / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=" * 78)
    print(f"[v89.0] Verdict: {verdict} (test_doc_clusters={exp1['n_test_doc_clusters']})")
    print(
        f"  Exp1 (AG_News Cls 192 docs / 576 views): v5.1={cm['fusion']['accuracy']:.4f} vs "
        f"{cm['best_single_acc']['name']}={cm['best_single_acc']['accuracy']:.4f} "
        f"(+{cm['margin_vs_best_single_acc']['mean_delta']*100:.2f}pp, "
        f"95% CI [{cm['margin_vs_best_single_acc']['ci_low']:+.4f}, {cm['margin_vs_best_single_acc']['ci_high']:+.4f}]) -> {cls_rep['verdict']}"
    )
    print(
        f"  Exp2 (16-class latent probe, NOT vocab PPL): NLL={lm['fusion']['nll']:.4f} vs "
        f"{lm['best_single']['name']}={lm['best_single']['nll']:.4f} "
        f"(-{lm['perplexity_reduction_pct']:.2f}%, 95% CI [{lm['nll_reduction_vs_best_single']['ci_low']:+.4f}, {lm['nll_reduction_vs_best_single']['ci_high']:+.4f}]) -> {exp2['verdict']}"
    )
    print(f"  Exp3 (v5.1 + Brain Iso): all_passed={eng_pass}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
