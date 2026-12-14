"""`mamba_ssm.ops.triton.ssd_combined` on CPU: the Mamba2 SSD (state space duality) chunked scan.

`mamba_chunk_scan_combined` follows the Triton pipeline's semantics (`_mamba_chunk_scan_combined_fwd`):
  1. `_chunk_cumsum_fwd`: dt = dt + dt_bias; dt = softplus(dt) where dt <= 20 (dt_softplus); dt clamped to
     dt_limit when dt_limit != (0, inf); dA = dt * A, cumulated inside each chunk of `chunk_size` tokens.
  2. the SSD itself, computed like mamba_ssm's `ssd_minimal_discrete` (modules/ssd_minimal.py) on
     X = x * dt and A * dt: intra-chunk (diagonal blocks), per-chunk states, inter-chunk state passing (starting
     from `initial_states`), state -> output.
  3. `_chunk_scan_fwd` epilogue: y += x * D (D per head or per head and channel), then y *= silu(z) if z is given.
Groups: head h reads B/C of group h // (nheads // ngroups).
The sequence is zero-padded to a multiple of chunk_size with dt = 0 on the padding (the kernels mask it), so the
final state is the state after the last real token. Float32 math; `out` has x's dtype, the final state is float32.

`mamba_split_conv1d_scan_combined` follows `mamba_split_conv1d_scan_ref` (split zxbcdt, causal depthwise conv1d +
activation, scan, gated RMSNorm with group_size = dim // ngroups as in the fused kernel, out projection).
"""

import torch
import torch.nn.functional as F

from .layernorm_gated import rmsnorm_fn


def _segsum(x):
    """Stable segment sum (ssd_minimal.segsum): out[..., i, j] = sum_{k=j+1..i} x[..., k] for j <= i, else -inf."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)  # [..., T(i), T(j)] with x[..., i, j] = x_i
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~mask, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~mask, -torch.inf)


def _ssd_minimal_discrete(X, A, B, C, block_len, initial_states=None):
    """mamba_ssm.modules.ssd_minimal.ssd_minimal_discrete.
    X: (b, L, h, p)  A: (b, L, h)  B, C: (b, L, h, n); L a multiple of block_len.
    Returns Y (b, L, h, p) and the final state (b, h, p, n)."""
    b, L = X.shape[:2]
    c = L // block_len
    X, A, B, C = [t.reshape(b, c, block_len, *t.shape[2:]) for t in (X, A, B, C)]
    A = A.permute(0, 3, 1, 2)  # b h c l
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. intra-chunk output (diagonal blocks)
    Lmat = torch.exp(_segsum(A))  # b h c l s
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Lmat, X)

    # 2. state at the end of each chunk (B terms)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_states, X)

    # 3. inter-chunk recurrence (A terms)
    if initial_states is None:
        initial_states = torch.zeros_like(states[:, :1])
    states = torch.cat([initial_states, states], dim=1)
    decay_chunk = torch.exp(_segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))  # b h z c
    new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. state -> output (C terms)
    state_decay_out = torch.exp(A_cumsum)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, states, state_decay_out)

    Y = (Y_diag + Y_off).reshape(b, c * block_len, *Y_diag.shape[3:])
    return Y, final_state


def _process_dt(dt, dt_bias=None, dt_softplus=False, dt_limit=(0.0, float("inf"))):
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = torch.where(dt <= 20.0, F.softplus(dt), dt)
    if tuple(dt_limit) != (0.0, float("inf")):
        dt = dt.clamp(min=dt_limit[0], max=dt_limit[1])
    return dt


def mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None, initial_states=None,
                              seq_idx=None, cu_seqlens=None, dt_softplus=False, dt_limit=(0.0, float("inf")),
                              return_final_states=False, return_varlen_states=False):
    """
    x: (batch, seqlen, nheads, headdim)    dt: (batch, seqlen, nheads)    A: (nheads,)
    B, C: (batch, seqlen, ngroups, dstate)  D: (nheads, headdim) or (nheads,)  z: like x
    dt_bias: (nheads,)  initial_states: (batch, nheads, headdim, dstate)
    Return: out (batch, seqlen, nheads, headdim)[, final_states (batch, nheads, headdim, dstate)]
    """
    if seq_idx is not None or cu_seqlens is not None or return_varlen_states:
        raise NotImplementedError("CPU stand-in: varlen (seq_idx / cu_seqlens) is not supported")
    batch, seqlen, nheads, headdim = x.shape
    ngroups = B.shape[2]
    assert nheads % ngroups == 0
    dtype = x.dtype
    dt = _process_dt(dt, dt_bias, dt_softplus, dt_limit)  # (b, l, h), float32
    xf = x.float()
    Bf = B.float().repeat_interleave(nheads // ngroups, dim=2)
    Cf = C.float().repeat_interleave(nheads // ngroups, dim=2)
    pad = (chunk_size - seqlen % chunk_size) % chunk_size
    if pad:
        xf_p, Bf, Cf = [F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (xf, Bf, Cf)]
        dt_p = F.pad(dt, (0, 0, 0, pad))  # dt = 0 on padding: no input, no decay
    else:
        xf_p, dt_p = xf, dt
    X = xf_p * dt_p[..., None]
    Adt = A.float()[None, None, :] * dt_p
    init = initial_states.float()[:, None] if initial_states is not None else None
    y, final_state = _ssd_minimal_discrete(X, Adt, Bf, Cf, chunk_size, initial_states=init)
    y = y[:, :seqlen]
    if D is not None:
        Df = D.float()
        y = y + xf * (Df[:, None] if Df.dim() == 1 else Df)
    if z is not None:
        y = y * F.silu(z.float())
    out = y.to(dtype).contiguous()  # the kernel writes a fresh (batch, seqlen, nheads, headdim) tensor
    final_state = final_state.contiguous()
    return (out, final_state) if return_final_states else out


def mamba_split_conv1d_scan_combined(zxbcdt, conv1d_weight, conv1d_bias, dt_bias, A, D, chunk_size,
                                     initial_states=None, seq_idx=None, dt_limit=(0.0, float("inf")),
                                     return_final_states=False, activation="silu", rmsnorm_weight=None,
                                     rmsnorm_eps=1e-6, outproj_weight=None, outproj_bias=None, headdim=None,
                                     ngroups=1, norm_before_gate=True):
    """zxbcdt: (batch, seqlen, 2 * dim + 2 * ngroups * dstate + nheads), conv1d_weight: (dim + 2*ngroups*dstate, width)."""
    from causal_conv1d import causal_conv1d_fn

    if seq_idx is not None:
        raise NotImplementedError("CPU stand-in: seq_idx is not supported")
    if D.dim() == 1:
        assert headdim is not None
        (nheads,) = D.shape
    else:
        nheads, headdim = D.shape
    batch, seqlen, _ = zxbcdt.shape
    dim = nheads * headdim
    dstate = (zxbcdt.shape[-1] - 2 * dim - nheads) // ngroups // 2
    z, xBC, dt = torch.split(zxbcdt, [dim, dim + 2 * ngroups * dstate, nheads], dim=-1)
    xBC = causal_conv1d_fn(xBC.transpose(1, 2), conv1d_weight, conv1d_bias, activation=activation).transpose(1, 2)
    x, B, C = torch.split(xBC, [dim, ngroups * dstate, ngroups * dstate], dim=-1)
    x = x.reshape(batch, seqlen, nheads, headdim)
    B = B.reshape(batch, seqlen, ngroups, dstate)
    C = C.reshape(batch, seqlen, ngroups, dstate)
    zh = z.reshape(batch, seqlen, nheads, headdim)
    res = mamba_chunk_scan_combined(x, dt, A, B, C, chunk_size, D=D, z=zh if rmsnorm_weight is None else None,
                                    dt_bias=dt_bias, initial_states=initial_states, dt_softplus=True,
                                    dt_limit=dt_limit, return_final_states=return_final_states)
    out, final_states = res if return_final_states else (res, None)
    out = out.reshape(batch, seqlen, dim)
    if rmsnorm_weight is not None:
        out = rmsnorm_fn(out, rmsnorm_weight, None, z=z, eps=rmsnorm_eps, group_size=dim // ngroups,
                         norm_before_gate=norm_before_gate)
    if outproj_weight is not None:
        out = F.linear(out, outproj_weight, outproj_bias)
    return (out, final_states) if return_final_states else out
