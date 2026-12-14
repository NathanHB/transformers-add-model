"""`fla.modules.FusedRMSNormGated` on CPU (fla-core 0.5.2 `rms_norm_gated` kernel):
    y = x / sqrt(mean(x^2) + eps) * weight * act(g),  act(g) = sigmoid(g) or g * sigmoid(g) (swish/silu),
in float32, cast back to x's dtype. Optional `residual` is added to x first (returned too with `prenorm`)."""

from typing import Optional

import torch
from torch import nn

from fla.utils import compute_dtype


class FusedRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, elementwise_affine: bool = True, eps: float = 1e-5,
                 activation: str = 'swish', device: Optional[torch.device] = None,
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.activation = activation
        if self.activation not in ['swish', 'silu', 'sigmoid']:
            raise ValueError(f"Unsupported activation: {self.activation}")
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        if self.elementwise_affine:
            nn.init.ones_(self.weight)

    def __repr__(self) -> str:
        s = f"{self.__class__.__name__}({self.hidden_size}"
        if not self.elementwise_affine:
            s += f", elementwise_affine={self.elementwise_affine}"
        return s + f", eps={self.eps}, activation={self.activation})"

    def forward(self, x: torch.Tensor, g: torch.Tensor, residual: Optional[torch.Tensor] = None,
                prenorm: bool = False, residual_in_fp32: bool = False):
        dtype = x.dtype
        cd = compute_dtype(x)
        xf = x.to(cd)
        if residual is not None:
            xf = xf + residual.to(cd)
        residual_out = xf if residual_in_fp32 else xf.to(dtype)
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.to(cd)
        gf = g.to(cd)
        y = y * (torch.sigmoid(gf) if self.activation == 'sigmoid' else gf * torch.sigmoid(gf))
        y = y.to(dtype)
        return (y, residual_out) if prenorm else y
