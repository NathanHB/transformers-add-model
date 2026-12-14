"""CPU stand-in for `causal_conv1d` (Dao-AILab/causal-conv1d 1.5.x): depthwise causal 1D convolution, written from
its torch references `causal_conv1d_ref` / `causal_conv1d_update_ref`. Inference only.

    causal_conv1d_fn(x, weight, bias=None, initial_states=None, return_final_states=False, activation=None)
        x (batch, dim, seqlen), weight (dim, width): out[t] = sum_k weight[:, k] * x[t - (width - 1) + k] (+ bias),
        left zero padding (or `initial_states` (batch, dim, width - 1)); activation None or "silu"/"swish".
    causal_conv1d_update(x, conv_state, weight, bias=None, activation=None)
        x (batch, dim) or (batch, dim, seqlen); conv_state (batch, dim, state_len) is shifted IN PLACE and the new
        input appended, the output is the convolution over [conv_state, x].
Computed in weight's dtype, cast back to x's dtype.
"""

import torch
import torch.nn.functional as F

__version__ = "1.5.0+cpu"


def causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False,
                     final_states_out=None, activation=None):
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None, silu, or swish")
    if seq_idx is not None:
        raise NotImplementedError("CPU stand-in: seq_idx is not supported")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states.to(weight.dtype), x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    final_states = None
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(dtype_in)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
            final_states = final_states_out
    out = (out if activation is None else F.silu(out)).to(dtype_in)
    return (out, final_states) if return_final_states else out


def causal_conv1d_update(x, conv_state, weight, bias=None, activation=None, cache_seqlens=None,
                         conv_state_indices=None):
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None, silu, or swish")
    if cache_seqlens is not None or conv_state_indices is not None:
        raise NotImplementedError("CPU stand-in: cache_seqlens / conv_state_indices are not supported")
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    assert conv_state.shape == (batch, dim, state_len) and state_len >= width - 1
    x_new = torch.cat([conv_state.to(weight.dtype), x.to(weight.dtype)], dim=-1)
    conv_state.copy_(x_new[:, :, -state_len:].to(conv_state.dtype))
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[:, :, -seqlen:]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype_in)
