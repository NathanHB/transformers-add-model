"""CPU versions of DeepSeek-V4's GPU kernels (`inference/kernel.py`, tilelang, CUDA only) and of
`fast_hadamard_transform`, written from the kernels' source so `inference/model.py` runs unchanged on CPU.
`run_original.py` installs them; DeepSeek's files are not modified.

Exact, in float32:
  - sparse_attn: attention over the gathered top-k keys, with the per-head attention sink in the softmax
  - hc_split_sinkhorn: the hyper-connection pre/post weights and the Sinkhorn-normalized combination matrix
  - hadamard_transform: the orthonormal Walsh-Hadamard transform
  - fp8_gemm: block-dequantized matmul (for FP8 weights)

Activation quantization (`act_quant(..., inplace=True)`, `fp4_act_quant(..., inplace=True)`): DeepSeek's code
quantizes and dequantizes some activations in place (FP8 for the KV cache's non-rope dims, FP4 for the
indexer's q and KV) to match how the model was trained (QAT). transformers runs models in full precision, and
the reference implementation doesn't simulate this, so by default these calls leave the tensor unchanged.
Set SIMULATE_ACTIVATION_QUANT = True to reproduce it. With it off, the indexer's Hadamard rotation of q and KV
cancels out in their dot products.

FP4 weights (fp4_gemm) are not supported: build the model with `expert_dtype=None` (bf16/fp32 experts).
"""

import torch
import torch.nn.functional as F

SIMULATE_ACTIVATION_QUANT = False
FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _pow2_ceil(x):
    """2^ceil(log2(x)): the power-of-two scales of the ue8m0 / e8m0 formats."""
    return torch.exp2(torch.ceil(torch.log2(x)))


def _blocks(x, block_size):
    return x.float().unflatten(-1, (-1, block_size))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """Block-wise FP8 quantization along the last dim. inplace=True: quantize + dequantize back into x
    (skipped unless SIMULATE_ACTIVATION_QUANT; simulating needs the last dim to be a multiple of block_size,
    as in DeepSeek's kernel)."""
    if inplace and not SIMULATE_ACTIVATION_QUANT:
        return x
    blocks = _blocks(x, block_size)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = _pow2_ceil(amax / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    if inplace:
        if SIMULATE_ACTIVATION_QUANT:
            q = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
            x.copy_(q.flatten(-2).to(x.dtype))
        return x
    y = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).flatten(-2).to(torch.float8_e4m3fn)
    return y, scale.squeeze(-1).to(scale_dtype)


def _to_fp4_grid(v):
    """Round to the nearest FP4 (e2m1) value, keeping the sign."""
    grid = FP4_GRID.to(v.device)
    idx = (v.abs().unsqueeze(-1) - grid).abs().argmin(-1)
    return grid[idx] * v.sign()


def fp4_act_quant(x, block_size=32, inplace=False):
    """Block-wise FP4 quantization with power-of-two scales. Only inplace=True (quantize + dequantize) is supported."""
    if not inplace:
        raise NotImplementedError("FP4 activations are only used in place (quant + dequant) by the model")
    if SIMULATE_ACTIVATION_QUANT:
        blocks = _blocks(x, block_size)
        amax = blocks.abs().amax(-1, keepdim=True).clamp(min=6 * 2.0**-126)
        scale = _pow2_ceil(amax / FP4_MAX)
        q = _to_fp4_grid((blocks / scale).clamp(-FP4_MAX, FP4_MAX)) * scale
        x.copy_(q.flatten(-2).to(x.dtype))
    return x


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    """C[M, N] = A[M, K] @ B[N, K]^T, A scaled per 128 on K, B per 128x128 block."""
    a_full = (a.float().unflatten(-1, (-1, 128)) * a_s.float().unsqueeze(-1)).flatten(-2)
    n, k = b.shape
    b_scale = b_s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return F.linear(a_full, b.float() * b_scale).to(torch.get_default_dtype())


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32):
    raise NotImplementedError("FP4 weights are not supported on CPU: build the model with expert_dtype=None")


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """o[b, m, h] = softmax over the top-k gathered keys (index -1 = masked) plus the head's sink logit.

    q: [b, m, h, d], kv: [b, n, d] (one KV head shared by all query heads), attn_sink: [h],
    topk_idxs: [b, m, topk] (int, -1 for none). Values are the keys themselves (MQA with shared KV).
    """
    b, m, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    gathered = torch.gather(kv.float().unsqueeze(1).expand(b, m, -1, d), 2,
                            idx.clamp(min=0).unsqueeze(-1).expand(b, m, idx.size(-1), d))  # [b, m, topk, d]
    scores = torch.einsum("bmhd,bmtd->bmht", q.float(), gathered) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    sink = attn_sink.float().view(1, 1, h, 1).expand(b, m, h, 1)
    probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("bmht,bmtd->bmhd", probs, gathered).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """Hyper-connection weights from the mixing logits: pre [b,s,hc], post [b,s,hc], comb [b,s,hc,hc]."""
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hadamard_transform(x, scale=1.0):
    """Walsh-Hadamard transform along the last dim (a power of two), times `scale`
    (fast_hadamard_transform.hadamard_transform)."""
    n = x.size(-1)
    assert n & (n - 1) == 0, "the last dim must be a power of two"
    y = x.float().reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(-1, n // (2 * h), 2, h)
        y = torch.cat([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], dim=-1).view(-1, n)
        h *= 2
    return (y * scale).view(x.shape).to(x.dtype)
