"""CPU versions of DeepSeek-V3.2-Exp's GPU kernels (`inference/kernel.py`, tilelang, CUDA only) and of
`fast_hadamard_transform`, written from the kernels' source so `inference/model.py` runs unchanged on CPU.
`run_original.py` installs them; DeepSeek's files are not modified.

  - act_quant: block-wise FP8 quantization (returns the quantized tensor and its per-block scales)
  - fp8_index: the lightning indexer's score, o[b, m, n] = sum_h relu(q[b, m, h] . k[b, n]) * q_s[b, m, h] * k_s[b, n]
  - fp8_gemm: block-dequantized matmul (only for FP8 weights, which the runner doesn't use)
  - hadamard_transform: the orthonormal Walsh-Hadamard transform

Activation quantization: DeepSeek's code quantizes some activations to FP8 to match deployment: the MLA latent
`kv` (quantized then dequantized, "we simulate the precision" in model.py) and the indexer's q and k (scored
in FP8 by fp8_index, k cached in FP8). transformers runs models in full precision and the reference
implementation doesn't simulate this, so by default act_quant is the identity: it returns the input
(unquantized, float32) with unit scales, and run_original.py keeps the indexer's key cache in float32.
fp8_index then computes the exact float32 score. With no quantization, the indexer's Hadamard rotation of q
and k cancels out in their dot products. Set SIMULATE_ACTIVATION_QUANT = True (before building the model) to
reproduce DeepSeek's FP8 rounding instead.
"""

import torch
import torch.nn.functional as F

SIMULATE_ACTIVATION_QUANT = False
FP8_MAX = 448.0


def _pow2_ceil(x):
    """2^ceil(log2(x)): the power-of-two scales of the ue8m0 format (scale_fmt is not None)."""
    return torch.exp2(torch.ceil(torch.log2(x)))


def act_quant(x, block_size=128, scale_fmt=None):
    """Block-wise FP8 quantization along the last dim: (y [..., N], scales [..., N // block_size]).

    Default (SIMULATE_ACTIVATION_QUANT False): y = x in float32, scales = 1, so y * scale == x exactly.
    Simulated: y in float8_e4m3fn and scale = amax / 448 per block (rounded up to a power of two when
    scale_fmt is set), as in DeepSeek's act_quant_kernel."""
    n = x.size(-1)
    assert n % block_size == 0, f"Last dimension size must be divisible by block_size (block_size={block_size})"
    if not SIMULATE_ACTIVATION_QUANT:
        return x.float(), x.new_ones(*x.shape[:-1], n // block_size, dtype=torch.float32)
    blocks = x.float().unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    scale = _pow2_ceil(amax / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    y = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).flatten(-2).to(torch.float8_e4m3fn)
    return y, scale.squeeze(-1)


def fp8_index(q, q_s, k, k_s):
    """Index scores [b, m, n] (fp8_index_kernel): relu(q . k) per head, times the head's weight q_s, summed over
    heads, times the key's scale k_s.

    q: [b, m, h, d], q_s: [b, m, h] (a trailing size-1 dim is accepted: model.py passes [b, m, h, 1]),
    k: [b, n, d], k_s: [b, n] (or [b, n, 1])."""
    b, m, h, d = q.shape
    q_s = q_s.float().reshape(b, m, h)
    k_s = k_s.float().reshape(b, k.size(1))
    logits = torch.einsum("bmhd,bnd->bmhn", q.float(), k.float()).clamp_min(0)
    return torch.einsum("bmhn,bmh->bmn", logits, q_s) * k_s.unsqueeze(1)


def fp8_gemm(a, a_s, b, b_s):
    """C[M, N] = A[M, K] @ B[N, K]^T, A scaled per 128 on K, B per 128x128 block."""
    a_full = (a.float().unflatten(-1, (-1, 128)) * a_s.float().unsqueeze(-1)).flatten(-2)
    n, k = b.shape
    b_scale = b_s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return F.linear(a_full, b.float() * b_scale).to(torch.get_default_dtype())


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
