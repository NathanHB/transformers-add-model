"""`xformers.ops.fmha.memory_efficient_attention` on CPU.

Inputs are [batch, seq, heads, head_dim] (xformers' BMHK layout), as BLT passes them; the bias is one of the
classes in attn_bias.py, or None. The mask is materialized densely and the attention computed with PyTorch's SDPA.
"""

import torch
import torch.nn.functional as F

from . import attn_bias
from .attn_bias import AttentionBias


def memory_efficient_attention(query, key, value, attn_bias=None, p=0.0, scale=None, op=None):
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))  # BMHK -> BHMK
    mask = None
    if attn_bias is not None:
        mask = attn_bias.materialize((q.shape[-2], k.shape[-2]), device=q.device)  # bool, True = attend
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p, scale=scale)
    return out.transpose(1, 2)


__all__ = ["memory_efficient_attention", "attn_bias", "AttentionBias"]
