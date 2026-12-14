"""CPU stand-in for FlashAttention-3's `flash_attn_interface` (the `hopper/` build, CUDA-only), forward only.

HRM-Text imports two things from it:
  - `models/layers.py`: `flash_attn_with_kvcache` (inference with the static KV cache);
  - `models/flash_attention_prefixlm_v2.py`: `maybe_contiguous`, `_flash_attn_backward`, and it calls the raw op
    `torch.ops.flash_attn_3.fwd(...)` (varlen attention over packed sequences, used for training/no-cache forwards).

This module provides the same names with plain PyTorch math (softmax(q k^T * d^-0.5) v, computed in the inputs'
dtype), and registers `torch.ops.flash_attn_3.fwd` on import. Semantics follow FlashAttention:
  - varlen: sequence b's queries are q[cu_seqlens_q[b] : cu_seqlens_q[b] + n_q] with n_q = seqused_q[b] if given,
    else cu_seqlens_q[b+1] - cu_seqlens_q[b] (same for keys); the result is written into `out` in place for those
    rows only (FlashAttention-3 leaves other rows untouched).
  - causal with n_q != n_k is aligned bottom-right: query i sees keys j <= i + n_k - n_q.
  - flash_attn_with_kvcache: k / v (the new tokens) are written into k_cache / v_cache in place at positions
    cache_seqlens[b] ... cache_seqlens[b] + s - 1, then q attends to cache[:cache_seqlens[b] + s].
The backward is not implemented (inference only). Put this directory on sys.path before importing HRM-Text's
`models` package (run_original.py does).
"""

import torch

__all__ = ["flash_attn_with_kvcache", "maybe_contiguous", "_flash_attn_backward"]


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _flash_attn_backward(*args, **kwargs):
    raise NotImplementedError("CPU flash_attn_interface stand-in: forward only")


def _attend(q, k, v, causal, softmax_scale=None):
    """q [n_q, h, d], k / v [n_k, h, d] -> out [n_q, h, d], lse [h, n_q]."""
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    s = torch.einsum("qhd,khd->hqk", q, k) * scale
    if causal:
        n_q, n_k = q.shape[0], k.shape[0]
        keep = torch.ones(n_q, n_k, dtype=torch.bool, device=q.device).tril(n_k - n_q)
        s = s.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    out = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v)
    return out, lse


def _fwd(q, k, v, out=None, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,
         max_seqlen_q=None, max_seqlen_k=None, softmax_scale=None, is_causal=False, **unused):
    """torch.ops.flash_attn_3.fwd, the varlen case HRM-Text uses (packed q / k / v of shape [total, h, d])."""
    assert cu_seqlens_q is not None and cu_seqlens_k is not None, "stand-in only implements the varlen call"
    for name in ("k_new", "v_new", "q_v", "page_table", "kv_batch_idx", "leftpad_k", "rotary_cos", "rotary_sin"):
        assert unused.get(name) is None, f"stand-in does not implement {name}"
    assert unused.get("window_size_left", -1) == -1 and unused.get("window_size_right", -1) == -1
    assert not unused.get("softcap", 0.0)
    if out is None:
        out = torch.zeros_like(q)
    lse = torch.full((q.shape[-2], q.shape[0]), float("-inf"), dtype=torch.float32, device=q.device)
    for b in range(cu_seqlens_q.shape[0] - 1):
        qs, ks = int(cu_seqlens_q[b]), int(cu_seqlens_k[b])
        nq = int(seqused_q[b]) if seqused_q is not None else int(cu_seqlens_q[b + 1]) - qs
        nk = int(seqused_k[b]) if seqused_k is not None else int(cu_seqlens_k[b + 1]) - ks
        if nq == 0:
            continue
        assert nk > 0, "queries without keys"
        o, l = _attend(q[qs:qs + nq], k[ks:ks + nk], v[ks:ks + nk], is_causal, softmax_scale)
        out[qs:qs + nq] = o.to(out.dtype)
        lse[:, qs:qs + nq] = l.float()
    return out, lse, None, None


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, softmax_scale=None,
                            causal=False, num_splits=0, **unused):
    """q [B, s, h, d]; k_cache / v_cache [B, max_len, h, d] (updated in place with k / v [B, s, h, d])."""
    for name in ("rotary_cos", "rotary_sin", "cache_batch_idx", "cache_leftpad", "block_table"):
        assert unused.get(name) is None, f"stand-in does not implement {name}"
    B, s = q.shape[0], q.shape[1]
    if cache_seqlens is None:
        cache_seqlens = 0
    if not torch.is_tensor(cache_seqlens):
        cache_seqlens = torch.full((B,), int(cache_seqlens), dtype=torch.int32)
    out = torch.empty_like(q)
    for b in range(B):
        n = int(cache_seqlens[b])
        if k is not None:
            k_cache[b, n:n + s] = k[b]
            v_cache[b, n:n + s] = v[b]
            n += s
        o, _ = _attend(q[b], k_cache[b, :n], v_cache[b, :n], causal, softmax_scale)
        out[b] = o.to(out.dtype)
    return out


setattr(torch.ops.flash_attn_3, "fwd", _fwd)
