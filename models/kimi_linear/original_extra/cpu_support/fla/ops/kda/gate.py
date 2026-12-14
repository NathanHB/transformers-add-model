"""`fla.ops.kda.gate.fused_kda_gate` on CPU: fla-core 0.4.0's own torch reference (`kda_gate_ref`), which the Triton
kernel implements:  g -> -exp(A)[h] * softplus(g + g_bias), reshaped [..., H*D] -> [..., H, D], in float32."""

import torch
import torch.nn.functional as F


def fused_kda_gate(g: torch.Tensor, A: torch.Tensor, head_k_dim: int, g_bias: torch.Tensor | None = None,
                   beta: float = 1.0, threshold: float = 20.0) -> torch.Tensor:
    """g: [..., H*D] (A: [H] or [1, 1, H, 1], g_bias: [H*D]) -> float32 [..., H, D]."""
    H = A.numel()
    assert g.shape[-1] == H * head_k_dim
    g = g.float()
    if g_bias is not None:
        g = g + g_bias.float()
    g = g.view(*g.shape[:-1], H, head_k_dim)
    # softplus with the kernel's threshold: x when beta*x > threshold, else log(1 + exp(beta*x)) / beta
    gs = g * beta
    sp = torch.where(gs > threshold, g, torch.log(1.0 + torch.exp(gs)) / beta)
    return -A.float().view(-1).exp().unsqueeze(-1) * sp


kda_gate_ref = fused_kda_gate
