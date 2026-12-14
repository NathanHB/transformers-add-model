"""CPU versions of the flash-attn functions MiniMax-Text-01's remote code calls, so it runs unchanged on CPU.

`modeling_minimax_text_01.py` always builds its softmax-attention layers (attn_type 1) as
`MiniMaxText01FlashAttention2`, whose forward calls `flash_attn_func` / `flash_attn_varlen_func` and
flash-attn's `bert_padding` helpers. Those are imported only when flash-attn 2 is available (CUDA), so on CPU
the names are undefined. `install()` defines them in the remote module instead; MiniMax's files are not
modified. Run with /opt/original/venv/bin/python:

    import sys; sys.path.insert(0, "/app/original/cpu_support")
    import flash_attn_cpu
    flash_attn_cpu.install()            # before loading the model
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained("/app/original/MiniMax-Text-01", trust_remote_code=True, num_hidden_layers=3, ...)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).float().eval()

Semantics are those of flash-attn >= 2.1 (the CUDA kernels the code was written for), computed exactly in the
inputs' dtype (float32 here):
  - q/k/v are [batch, seq, heads, head_dim] ([total_tokens, heads, head_dim] for varlen); k/v may have fewer
    heads than q (grouped-query attention: query head h uses key/value head h // (heads_q // heads_kv)).
  - causal masks are aligned to the bottom-right corner (query i of q_len attends to keys
    j <= i + k_len - q_len), so one decoding query attends to every cached key.
  - softmax_scale defaults to 1 / sqrt(head_dim); dropout is not supported (inference only).
  - window_size (sliding window) is not supported: the released config has sliding_window null.
  - unpad_input returns 4 values, as in the flash-attn versions of the time (the code unpacks 4).

Padding (MASK_PADDING_IN_SOFTMAX_ATTENTION): `MiniMaxText01DecoderLayer.forward` passes the padding mask to its
attention as `attn_mask=`, which `MiniMaxText01LightningAttention` reads but `MiniMaxText01FlashAttention2.forward`
does not (its parameter is `attention_mask`; `attn_mask` lands in **kwargs). So in the released code the
softmax-attention layers ignore the padding mask and attend to padding tokens, while the lightning layers mask
them: a bug for left-padded batches (sequences without padding are unaffected). (Its own varlen path,
`_upad_input`, could not take the mask anyway: it reshapes the query with the key/value head count, which fails
with grouped-query attention.) transformers models mask padding in every layer, so by default `install()` gives
the softmax-attention layers the padding mask: `flash_attn_func` then leaves padding keys out of the softmax and
returns zeros at padding queries (what flash-attn's varlen path + pad_input give). Set
MASK_PADDING_IN_SOFTMAX_ATTENTION = False to run the released behaviour unchanged.
"""

import math
import sys

import torch
import torch.nn.functional as F

MASK_PADDING_IN_SOFTMAX_ATTENTION = True
_padding_mask = None  # [batch, seq] (1 = real token) of the softmax-attention call in progress, see above


def _attend(q, k, v, softmax_scale, causal, mask=None):
    """q [q_len, h, d], k/v [k_len, h_kv, d] -> [q_len, h, d]. mask [>= k_len] (1 = real token): padding keys are
    left out, padding queries get zeros."""
    q_len, h, d = q.shape
    k_len, h_kv, _ = k.shape
    if h != h_kv:
        k = k.repeat_interleave(h // h_kv, dim=1)
        v = v.repeat_interleave(h // h_kv, dim=1)
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(d)
    scores = torch.einsum("qhd,khd->hqk", q, k) * scale
    if causal:
        allowed = torch.arange(k_len, device=q.device)[None, :] <= torch.arange(q_len, device=q.device)[:, None] + (k_len - q_len)
        scores = scores.masked_fill(~allowed, float("-inf"))
    if mask is not None:
        real = mask.to(torch.bool)
        scores = scores.masked_fill(~real[-k_len:][None, None, :], float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    probs = torch.nan_to_num(probs)  # a query with no allowed key gets a zero output, as in flash-attn
    out = torch.einsum("hqk,khd->qhd", probs, v)
    if mask is not None:
        out = out * real[-q_len:][:, None, None].to(out.dtype)
    return out


def _check(dropout_p, window_size):
    if dropout_p:
        raise NotImplementedError("dropout is not supported on CPU (inference only)")
    if window_size is not None and tuple(window_size) != (-1, -1):
        raise NotImplementedError("sliding-window attention is not supported on CPU")


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=None, **kwargs):
    """q [b, q_len, h, d], k/v [b, k_len, h_kv, d] -> [b, q_len, h, d]."""
    _check(dropout_p, window_size)
    mask = _padding_mask
    return torch.stack([_attend(q[i], k[i], v[i], softmax_scale, causal, None if mask is None else mask[i])
                        for i in range(q.shape[0])])


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None, dropout_p=0.0,
                           softmax_scale=None, causal=False, window_size=None, **kwargs):
    """Packed sequences: q [total_q, h, d], k/v [total_k, h_kv, d]; sequence i is rows
    cu_seqlens[i]:cu_seqlens[i+1]. -> [total_q, h, d]."""
    _check(dropout_p, window_size)
    out = torch.zeros_like(q)
    for i in range(len(cu_seqlens_q) - 1):
        qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
        ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
        out[qs:qe] = _attend(q[qs:qe], k[ks:ke], v[ks:ke], softmax_scale, causal)
    return out


# flash_attn.bert_padding
def index_first_axis(x, indices):
    """x [total, ...] -> x[indices]."""
    return x[indices]


def unpad_input(hidden_states, attention_mask):
    """hidden_states [b, s, ...], attention_mask [b, s] (1 = real token) ->
    (real tokens [n, ...], their indices in the flattened [b*s] batch, cu_seqlens [b+1] int32, max_seqlen)."""
    seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen = int(seqlens.max().item())
    cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
    return hidden_states.flatten(0, 1)[indices], indices, cu_seqlens, max_seqlen


def pad_input(hidden_states, indices, batch, seqlen):
    """Inverse of unpad_input: [n, ...] -> [batch, seqlen, ...], zeros at the padding positions."""
    out = torch.zeros(batch * seqlen, *hidden_states.shape[1:], dtype=hidden_states.dtype, device=hidden_states.device)
    out[indices] = hidden_states
    return out.view(batch, seqlen, *hidden_states.shape[1:])


NAMES = {
    "flash_attn_func": flash_attn_func,
    "flash_attn_varlen_func": flash_attn_varlen_func,
    "index_first_axis": index_first_axis,
    "pad_input": pad_input,
    "unpad_input": unpad_input,
    "_flash_supports_window_size": False,
}


def _mask_padding(forward):
    def wrapped(self, hidden_states, attention_mask=None, *args, **kwargs):
        global _padding_mask
        attn_mask = kwargs.pop("attn_mask", None)
        if attention_mask is not None or not MASK_PADDING_IN_SOFTMAX_ATTENTION or attn_mask is None:
            return forward(self, hidden_states, attention_mask, *args, **kwargs)
        _padding_mask = attn_mask
        try:
            return forward(self, hidden_states, None, *args, **kwargs)  # the flash_attn_func path, masked
        finally:
            _padding_mask = None

    wrapped._cpu_mask_padding = True
    return wrapped


def patch_module(module):
    """Define the flash-attn names in an already imported remote module (where they are missing), and (see
    MASK_PADDING_IN_SOFTMAX_ATTENTION) give its softmax-attention layers the padding mask."""
    for name, value in NAMES.items():
        if not hasattr(module, name):
            setattr(module, name, value)
    cls = getattr(module, "MiniMaxText01FlashAttention2", None)
    if cls is not None and not getattr(cls.forward, "_cpu_mask_padding", False):
        cls.forward = _mask_padding(cls.forward)
    return module


def install():
    """Patch every remote module transformers loads from now on (trust_remote_code), and those already loaded."""
    from transformers import dynamic_module_utils as dmu

    for name, module in list(sys.modules.items()):
        if name.startswith("transformers_modules.") and name.endswith("modeling_minimax_text_01"):
            patch_module(module)
    if getattr(dmu.get_class_in_module, "_cpu_flash_attn", False):
        return
    original = dmu.get_class_in_module

    def get_class_in_module(class_name, module_path, *args, **kwargs):
        cls = original(class_name, module_path, *args, **kwargs)
        patch_module(sys.modules[cls.__module__])
        return cls

    get_class_in_module._cpu_flash_attn = True
    dmu.get_class_in_module = get_class_in_module
