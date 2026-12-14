"""`mamba_ssm.ops.triton.layernorm_gated` on CPU: the gated (Layer/RMS)Norm of Mamba2, written from mamba_ssm's
`rms_norm_ref` / `layer_norm_ref` (the torch references of the Triton `_layer_norm_fwd` kernel).

    z is None:                    out = norm(x) * weight (+ bias)
    norm_before_gate=True:        out = norm(x) * weight (+ bias) * silu(z)
    norm_before_gate=False:       out = norm(x * silu(z)) * weight (+ bias)

With `group_size`, the last dimension is split into groups of `group_size` channels, each normalized on its own
(statistics per group), then weight/bias are applied over the full dimension. Computed in float32 (upcast), the
result is cast back to x's dtype."""

import torch
import torch.nn.functional as F
from torch import nn


def _norm_ref(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, is_rms_norm=True):
    dtype = x.dtype
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    x = x.float()
    z = z.float() if z is not None else None
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    N = x.shape[-1]
    gs = N if group_size is None else group_size
    if N % gs != 0:
        raise ValueError(f"hidden size {N} is not a multiple of group_size {gs}")
    xg = x.reshape(*x.shape[:-1], N // gs, gs)
    if not is_rms_norm:
        xg = xg - xg.mean(dim=-1, keepdim=True)
    rstd = 1 / torch.sqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
    out = (xg * rstd).reshape(x.shape) * weight
    if bias is not None:
        out = out + bias
    if z is not None and norm_before_gate:
        out = out * F.silu(z)
    return out.to(dtype)


def rmsnorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True):
    return _norm_ref(x, weight, bias, z=z, eps=eps, group_size=group_size,
                     norm_before_gate=norm_before_gate, is_rms_norm=True)


def layernorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True, is_rms_norm=False):
    return _norm_ref(x, weight, bias, z=z, eps=eps, group_size=group_size,
                     norm_before_gate=norm_before_gate, is_rms_norm=is_rms_norm)


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate

    def forward(self, x, z=None):
        return rmsnorm_fn(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                          norm_before_gate=self.norm_before_gate)


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5, group_size=None, norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(hidden_size, device=device, dtype=dtype))
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate

    def forward(self, x, z=None):
        return layernorm_fn(x, self.weight, self.bias, z=z, eps=self.eps, group_size=self.group_size,
                            norm_before_gate=self.norm_before_gate)
