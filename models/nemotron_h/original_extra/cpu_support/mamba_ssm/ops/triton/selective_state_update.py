"""`mamba_ssm.ops.triton.selective_state_update` on CPU: one recurrent decoding step, written from mamba_ssm's
`selective_state_update_ref`:

    dt  = dt + dt_bias;  dt = softplus(dt) where dt <= 20 (dt_softplus)
    state = state * exp(dt * A) + dt * B * x          (updated IN PLACE, like the kernel)
    out = state @ C + D * x;   out *= silu(z) if z is given

Head h reads B/C of group h // (nheads // ngroups). Float32 math; `out` has x's dtype, the state keeps its dtype.
"""

import torch
import torch.nn.functional as F


def selective_state_update(state, x, dt, A, B, C, D=None, z=None, dt_bias=None, dt_softplus=False,
                           state_batch_indices=None):
    """
    state: (batch, dim, dstate) or (batch, nheads, dim, dstate)
    x, dt, z: (batch, dim) or (batch, nheads, dim)
    A: (dim, dstate) or (nheads, dim, dstate)
    B, C: (batch, dstate) or (batch, ngroups, dstate)
    D, dt_bias: (dim,) or (nheads, dim)
    Return: out (batch, dim) or (batch, nheads, dim)
    """
    if state_batch_indices is not None:
        raise NotImplementedError("CPU stand-in: state_batch_indices is not supported")
    has_heads = state.dim() > 3
    st = state if has_heads else state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        D = D.unsqueeze(0)
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if dt_bias is not None and dt_bias.dim() == 1:
        dt_bias = dt_bias.unsqueeze(0)
    batch, nheads, dim, dstate = st.shape
    assert x.shape == (batch, nheads, dim)
    ngroups = B.shape[1]
    assert nheads % ngroups == 0
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = torch.where(dt <= 20.0, F.softplus(dt), dt)
    dA = torch.exp(dt[..., None] * A.float())  # (b, h, d, n)
    Bh = B.float().repeat_interleave(nheads // ngroups, dim=1)  # (b, h, n)
    Ch = C.float().repeat_interleave(nheads // ngroups, dim=1)
    dB = dt[..., None] * Bh[:, :, None, :]  # (b, h, d, n)
    new_state = st.float() * dA + dB * x.float()[..., None]
    st.copy_(new_state.to(st.dtype))
    out = torch.einsum("bhdn,bhn->bhd", st.float(), Ch)
    if D is not None:
        out = out + x.float() * D.float()
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(x.dtype)
    return out if has_heads else out.squeeze(1)
