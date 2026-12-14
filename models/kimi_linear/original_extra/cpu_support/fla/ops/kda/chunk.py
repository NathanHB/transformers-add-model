"""`fla.ops.kda.chunk_kda` on CPU: the chunked (WY / UT-transform) form of KDA with chunks of 64, as fla-core 0.4.0's
kernels and its torch reference `naive_chunk_kda` compute it. Mathematically identical to `fused_recurrent_kda`
(only the float32 summation order differs). Each sequence (batch row, or varlen piece) is zero-padded to a
multiple of 64 on its own, as the kernels chunk each sequence separately."""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ._common import prepare

CHUNK = 64


def _chunk_one(q, k, v, g, beta, S, BT=CHUNK):
    """One sequence. q, k, g: [T, H, K]; v: [T, H, V]; beta: [T, H]; S: [H, K, V]. Returns o [T, H, V], S."""
    T = q.shape[0]
    pad = (BT - T % BT) % BT
    q, k, v, g = (F.pad(x, (0, 0, 0, 0, 0, pad)) for x in (q, k, v, g))
    beta = F.pad(beta, (0, 0, 0, pad))
    # [H, NT, BT, ...]
    q, k, v, g = (x.transpose(0, 1).reshape(x.shape[1], -1, BT, x.shape[-1]) for x in (q, k, v, g))
    beta = beta.transpose(0, 1).reshape(beta.shape[1], -1, BT)
    g = g.cumsum(-2)  # cumulative log decay inside each chunk

    # A[c, i] = beta_c * sum_d k_c * exp(g_c - g_i) * k_i, strictly lower triangular, then
    # (I + A)^-1 by forward substitution (the UT transform), times diag(beta).
    upper = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)
    A = torch.zeros(*q.shape[:-1], BT, dtype=torch.float32, device=q.device)
    for i in range(BT):
        A[..., i] = torch.einsum('...cd,...d->...c', k * (g - g[..., i:i + 1, :]).exp(), k[..., i, :])
    A = -(A * beta[..., None]).masked_fill(upper, 0)
    for i in range(1, BT):
        A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
    A = (A + torch.eye(BT, dtype=torch.float32, device=q.device)) * beta[..., None, :]
    w = A @ (g.exp() * k)
    u = A @ v

    o = torch.zeros_like(v)
    strict = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    for c in range(q.shape[1]):
        q_c, k_c, u_c, g_c, w_c = q[:, c], k[:, c], u[:, c], g[:, c], w[:, c]
        Aqk = torch.zeros(q.shape[0], BT, BT, dtype=torch.float32, device=q.device)
        for j in range(BT):
            Aqk[..., j] = torch.einsum('...cd,...d->...c', q_c * (g_c - g_c[:, j:j + 1, :]).exp(), k_c[:, j])
        Aqk = Aqk.masked_fill(strict, 0)
        v_c = u_c - w_c @ S
        o[:, c] = (q_c * g_c.exp()) @ S + Aqk @ v_c
        S = S * g_c[:, -1].exp()[..., None]
        S = S + ((g_c[:, -1:] - g_c).exp() * k_c).transpose(-1, -2) @ v_c
    o = o.reshape(o.shape[0], -1, o.shape[-1])[:, :T].transpose(0, 1)
    return o, S


@torch.no_grad()
def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Same arguments and outputs as `fused_recurrent_kda` (o in v's dtype, float32 final state [N, H, K, V])."""
    out_dtype = v.dtype
    seqs, q, k, v, g, beta = prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel)
    B, T, H, K = k.shape
    o = torch.zeros(B, T, H, v.shape[-1], dtype=torch.float32, device=q.device)
    finals = []
    for n, (b, bos, eos) in enumerate(seqs):
        S = (initial_state[n].float().clone() if initial_state is not None
             else torch.zeros(H, K, v.shape[-1], dtype=torch.float32, device=q.device))
        if eos > bos:
            o[b, bos:eos], S = _chunk_one(q[b, bos:eos], k[b, bos:eos], v[b, bos:eos], g[b, bos:eos],
                                          beta[b, bos:eos], S)
        finals.append(S)
    final_state = torch.stack(finals) if output_final_state else None
    return o.to(out_dtype), final_state
