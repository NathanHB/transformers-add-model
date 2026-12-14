"""`fla.ops.kda.fused_recurrent_kda` on CPU: the token-by-token KDA recurrence (fla-core 0.4.0 runs it through
`fused_recurrent_gated_delta_rule` with a per-channel gate `gk`; same math as its `naive_recurrent_kda`):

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
    beta: torch.Tensor = None,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """q, k: [B, T, H, K]; v: [B, T, H, V]; g: [B, T, H, K] (log decay); beta: [B, T, H];
    initial_state: [N, H, K, V]. Returns o [B, T, H, V] (q's dtype) and the float32 final state [N, H, K, V] or None."""
    out_dtype = q.dtype
    seqs, q, k, v, g, beta = prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel)
    B, T, H, K = k.shape
    V = v.shape[-1]
    o = torch.zeros(B, T, H, V, dtype=torch.float32, device=q.device)
    finals = []
    for n, (b, bos, eos) in enumerate(seqs):
        S = (initial_state[n].float().clone() if initial_state is not None
             else torch.zeros(H, K, V, dtype=torch.float32, device=q.device))
        for t in range(bos, eos):
            S = S * g[b, t].exp()[..., None]
            kv_mem = (k[b, t][..., None] * S).sum(-2)  # [H, V]
            S = S + k[b, t][..., None] * (beta[b, t][..., None] * (v[b, t] - kv_mem))[:, None, :]
            o[b, t] = (q[b, t][..., None] * S).sum(-2)
        finals.append(S)
    final_state = torch.stack(finals) if output_final_state else None
    return o.to(out_dtype), final_state
