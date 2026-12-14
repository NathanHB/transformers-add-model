"""`fla.ops.kda.chunk_kda` on CPU: the chunked (WY / UT-transform) form of KDA with chunks of 64, as fla-core 0.5.2's
kernels and its torch reference `naive_chunk_kda` compute it, with the in-kernel gate (`_common.kda_gate`).
Mathematically identical to `fused_recurrent_kda` (only the float32 summation order differs).
Each sequence (batch row, or varlen piece) is zero-padded to a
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
    A = torch.zeros(*q.shape[:-1], BT, dtype=q.dtype, device=q.device)
    for i in range(BT):
        A[..., i] = torch.einsum('...cd,...d->...c', k * (g - g[..., i:i + 1, :]).exp(), k[..., i, :])
    A = -(A * beta[..., None]).masked_fill(upper, 0)
    for i in range(1, BT):
        A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
    A = (A + torch.eye(BT, dtype=q.dtype, device=q.device)) * beta[..., None, :]
    w = A @ (g.exp() * k)
    u = A @ v

    o = torch.zeros_like(v)
    strict = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    for c in range(q.shape[1]):
        q_c, k_c, u_c, g_c, w_c = q[:, c], k[:, c], u[:, c], g[:, c], w[:, c]
        Aqk = torch.zeros(q.shape[0], BT, BT, dtype=q.dtype, device=q.device)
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
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """fla-core 0.5.2's `chunk_kda` (same arguments; `A_log` [H] and `dt_bias` [H*K] come through kwargs as
    upstream). With `use_gate_in_kernel`, g is the raw gate input and the decay is `_common.kda_gate(g, A_log,
    dt_bias, lower_bound)`; otherwise g is the log decay itself. Returns o [B, T, H, V] in q's dtype and the
    float32 final state [N, H, K, V] (or None)."""
    if kwargs.get("cp_context") is not None or kwargs.get("return_intermediate_states") or \
            kwargs.get("state_v_first") or kwargs.get("transpose_state_layout"):
        raise NotImplementedError("cp_context / return_intermediate_states / state_v_first: not in this CPU stand-in")
    chunk_size = kwargs.get("chunk_size", CHUNK)
    if chunk_size not in (32, 64):
        raise ValueError(f"`chunk_size` must be either 32 or 64 for KDA, got {chunk_size}.")
    if initial_state is not None:
        assert initial_state.dtype in (torch.float32, torch.float64), "initial_state must be in float32."
    if safe_gate and use_gate_in_kernel:
        if lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")
    out_dtype = q.dtype
    seqs, q, k, v, g, beta = prepare(q, k, v, g, beta, scale, initial_state, cu_seqlens, use_qk_l2norm_in_kernel,
                                     use_gate_in_kernel, kwargs.get("A_log"), kwargs.get("dt_bias"), lower_bound,
                                     use_beta_sigmoid_in_kernel, allow_neg_eigval)
    B, T, H, K = k.shape
    o = torch.zeros(B, T, H, v.shape[-1], dtype=q.dtype, device=q.device)
    finals = []
    for n, (b, bos, eos) in enumerate(seqs):
        S = (initial_state[n].to(q.dtype).clone() if initial_state is not None
             else torch.zeros(H, K, v.shape[-1], dtype=q.dtype, device=q.device))
        if eos > bos:
            o[b, bos:eos], S = _chunk_one(q[b, bos:eos], k[b, bos:eos], v[b, bos:eos], g[b, bos:eos],
                                          beta[b, bos:eos], S, chunk_size)
        finals.append(S)
    final_state = torch.stack(finals) if output_final_state else None
    return o.to(out_dtype), final_state
