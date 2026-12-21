"""v93.0 — G3-v2 锚定正则与小步长缩放消融（检验反类抑制偏置碰撞是否可消解）。"""
from .g3_anchored_merge import kl_l2_anchor_loss, functional_similarity_weights, ties_merge_deltas

__all__ = ["kl_l2_anchor_loss", "functional_similarity_weights", "ties_merge_deltas"]
