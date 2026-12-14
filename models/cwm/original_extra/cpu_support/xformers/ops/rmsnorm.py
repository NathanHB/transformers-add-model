"""CPU `xformers.ops.rmsnorm.rms_norm`: x * rsqrt(mean(x^2) + eps) * weight over the last dimension, computed in
float32 (as xformers' Triton kernel does) and returned in the input dtype."""

import torch


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)
