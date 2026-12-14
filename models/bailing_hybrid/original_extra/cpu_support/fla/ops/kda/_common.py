import torch
import torch.nn.functional as F

from fla.utils import compute_dtype


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """fla's in-kernel l2norm: x / sqrt(sum(x^2) + eps) (eps added, not clamped as in F.normalize)."""
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def kda_gate(g: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor | None = None,
             lower_bound: float | None = None) -> torch.Tensor:
    """The gate `use_gate_in_kernel=True` fuses into both KDA kernels (fla-core 0.5.2: `kda_gate_chunk_cumsum` for
    `chunk_kda`, the `USE_GATE_IN_KERNEL` branch of `fused_recurrent_kda_fwd_kernel`; torch references
    `naive_kda_gate` and `naive_kda_lowerbound_gate`), on the raw g [..., H, K], in float32:

        x = g + dt_bias.view(H, K)                      (when dt_bias is given)
        lower_bound is None:  -exp(A_log[h]) * softplus(x)          (softplus = x when x > 20)
        lower_bound set:      lower_bound * sigmoid(exp(A_log[h]) * x)

    The kernels switch on `lower_bound is not None` alone; `safe_gate` only selects a faster, lower-precision
    matmul path in the chunk kernel (and requires lower_bound in [-5, 0)), it doesn't change the math."""
    H, K = g.shape[-2:]
    dt = compute_dtype(g)
    x = g.to(dt)
    if dt_bias is not None:
        x = x + dt_bias.to(dt).view(H, K)
    A = A_log.to(dt).view(H, 1).exp()
    if lower_bound is None:
        return -A * torch.where(x > 20.0, x, F.softplus(x))
    return lower_bound * torch.sigmoid(A * x)


def sequences(q: torch.Tensor, cu_seqlens):
    """[(batch row, start, end)] for each of the N sequences: batch rows, or the varlen pieces of row 0."""
    B, T = q.shape[:2]
    if cu_seqlens is None:
        return [(b, 0, T) for b in range(B)]
    if B != 1:
        raise ValueError(f"The batch size is expected to be 1 rather than {B} when using `cu_seqlens`."
                         f"Please flatten variable-length inputs before processing.")
    cu = cu_seqlens.tolist()
    return [(0, cu[n], cu[n + 1]) for n in range(len(cu) - 1)]


def prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel,
            use_gate_in_kernel=False, A_log=None, dt_bias=None, lower_bound=None,
            use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False):
    seqs = sequences(q, cu_seqlens)
    if initial_state is not None and initial_state.shape[0] != len(seqs):
        raise ValueError(f"The number of initial states is expected to be equal to the number of input sequences, "
                         f"i.e., {len(seqs)} rather than {initial_state.shape[0]}.")
    if q.shape[2] != v.shape[2]:
        raise NotImplementedError("GVA (more value heads than q/k heads) is not supported by this CPU stand-in")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    dt = compute_dtype(v)
    q, k, v, beta = (x.to(dt) for x in (q, k, v, beta))
    if use_beta_sigmoid_in_kernel:
        beta = beta.sigmoid() * (2.0 if allow_neg_eigval else 1.0)
    if use_gate_in_kernel:
        if A_log is None:
            raise AssertionError("A_log must be provided when use_gate_in_kernel=True.")
        g = kda_gate(g.to(dt), A_log, dt_bias, lower_bound)
    else:
        g = g.to(dt)
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q), l2norm(k)
    return seqs, q * scale, k, v, g, beta
