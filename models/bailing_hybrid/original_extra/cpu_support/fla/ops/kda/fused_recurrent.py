"""`fla.ops.kda.fused_recurrent_kda` on CPU: the token-by-token KDA recurrence of fla-core 0.5.2's
`fused_recurrent_kda_fwd_kernel` (same math as its `naive_recurrent_kda`), with the in-kernel gate
(`use_gate_in_kernel`: g_t = `_common.kda_gate(g_t, A_log, dt_bias, lower_bound)`; note this kernel has no
`safe_gate` argument, `lower_bound` alone selects the bounded gate):

    S_t = diag(exp(g_t)) S_{t-1}
    S_t = S_t + k_t (beta_t * (v_t - k_t^T S_t))^T
    o_t = (scale * q_t)^T S_t

per head, in float32, with q and k l2-normalized first when `use_qk_l2norm_in_kernel`. S is [K, V] per head."""

from typing import Optional, Tuple

import torch

from ._common import prepare


@torch.no_grad()
def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """q, k: [B, T, H, K]; v: [B, T, H, V]; g: [B, T, H, K] (log decay, or the raw gate input with
    `use_gate_in_kernel`); beta: [B, T, H]; initial_state: [N, H, K, V]. Returns o [B, T, H, V] (v's dtype, as the
    kernel writes into zeros_like(v)) and the float32 final state [N, H, K, V] or None."""
    if kwargs.get("state_v_first") or kwargs.get("transpose_state_layout"):
        raise NotImplementedError("state_v_first: not in this CPU stand-in")
    out_dtype = v.dtype
    seqs, q, k, v, g, beta = prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel,
                                     use_gate_in_kernel, A_log, dt_bias, lower_bound,
                                     use_beta_sigmoid_in_kernel, allow_neg_eigval)
    B, T, H, K = k.shape
    V = v.shape[-1]
    o = torch.zeros(B, T, H, V, dtype=q.dtype, device=q.device)
    finals = []
    for n, (b, bos, eos) in enumerate(seqs):
        S = (initial_state[n].to(q.dtype).clone() if initial_state is not None
             else torch.zeros(H, K, V, dtype=q.dtype, device=q.device))
        for t in range(bos, eos):
            S = S * g[b, t].exp()[..., None]
            kv_mem = (k[b, t][..., None] * S).sum(-2)  # [H, V]
            S = S + k[b, t][..., None] * (beta[b, t][..., None] * (v[b, t] - kv_mem))[:, None, :]
            o[b, t] = (q[b, t][..., None] * S).sum(-2)
        finals.append(S)
    final_state = torch.stack(finals) if output_final_state else None
    return o.to(out_dtype), final_state
