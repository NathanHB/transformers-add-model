import torch


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """fla's in-kernel l2norm: x / sqrt(sum(x^2) + eps) (eps added, not clamped as in F.normalize)."""
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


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


def prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel):
    seqs = sequences(q, cu_seqlens)
    if initial_state is not None and initial_state.shape[0] != len(seqs):
        raise ValueError(f"The number of initial states is expected to be equal to the number of input sequences, "
                         f"i.e., {len(seqs)} rather than {initial_state.shape[0]}.")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    if use_qk_l2norm_in_kernel:
        q, k = l2norm(q), l2norm(k)
    return seqs, q * scale, k, v, g, beta
