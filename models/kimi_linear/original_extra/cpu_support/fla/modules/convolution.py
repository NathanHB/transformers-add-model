"""`fla.modules.ShortConvolution` on CPU (fla-core 0.4.0, Triton backend semantics).

A depthwise causal conv1d (an `nn.Conv1d`, weight [D, 1, W]) on x [B, T, D], optional bias, silu, residual.
The cache / final state is [N, D, W]: the last W inputs of each sequence (zeros before its start).
  - prefill (B*T != N): each sequence (batch row, or `cu_seqlens` piece of row 0) is convolved on its own,
    preceded by the last W-1 columns of `cache` when given (zeros otherwise); with `output_final_state` the
    final state is the last W columns of [cache-or-zeros, x^T].
  - decode step (B*T == N, one token per sequence): the cache is shifted left by one with x appended,
    **updated in place**, and y = act(sum(cache * weight) + bias). As in the kernel, with no cache and no
    `output_final_state` the window is all zeros (y = act(bias)).
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from fla.ops.kda._common import sequences


def _act(y, activation):
    return F.silu(y) if activation in ('silu', 'swish') else y


class ShortConvolution(nn.Conv1d):
    def __init__(self, hidden_size: int, kernel_size: int, bias: bool = False,
                 activation: Optional[str] = 'silu', backend: Optional[str] = 'triton',
                 device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None, **kwargs):
        super().__init__(in_channels=hidden_size, out_channels=hidden_size, kernel_size=kernel_size,
                         groups=hidden_size, bias=bias, padding=kernel_size - 1, device=device, dtype=dtype)
        self.hidden_size = hidden_size
        self.activation = None
        if activation is not None:
            assert activation in ['silu', 'swish'], f"Activation `{activation}` not supported yet."
            self.activation = activation
        self.backend = backend

    @torch.no_grad()
    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None,
                cache: Optional[torch.Tensor] = None, output_final_state: bool = False,
                cu_seqlens: Optional[torch.LongTensor] = None, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        W = self.kernel_size[0]
        N = B if cu_seqlens is None else len(cu_seqlens) - 1
        if mask is not None:
            if cu_seqlens is not None:
                raise ValueError("`mask` and `cu_seqlens` cannot be provided at the same time")
            x = x * mask.unsqueeze(-1)
        weight = self.weight.float().squeeze(1)  # [D, W]
        bias = self.bias.float() if self.bias is not None else None

        if B * T == N:  # decoding: one token per sequence
            if output_final_state and cache is None:
                cache = x.new_zeros(N, D, W)
            xf = x.reshape(N, D).float()
            if cache is not None:
                window = torch.cat([cache[:, :, 1:].float(), xf[:, :, None]], dim=-1)
                cache.copy_(window.to(cache.dtype))
            else:
                window = torch.zeros(N, D, W, dtype=torch.float32, device=x.device)
            y = (window * weight).sum(-1)
            if bias is not None:
                y = y + bias
            y = _act(y, self.activation)
            if residual is not None:
                y = y + residual.reshape(N, D).float()
            return y.to(x.dtype).view(x.shape), cache

        y = torch.empty(B, T, D, dtype=torch.float32, device=x.device)
        finals = []
        for n, (b, bos, eos) in enumerate(sequences(x, cu_seqlens)):
            xs = x[b, bos:eos].float().t()  # [D, Tn]
            state = cache[n].float() if cache is not None else x.new_zeros(D, W, dtype=torch.float32)
            full = torch.cat([state[:, 1:], xs], dim=-1)  # [D, W-1+Tn]
            ys = F.conv1d(full[None], weight[:, None, :], bias, groups=D)[0]  # [D, Tn]
            y[b, bos:eos] = _act(ys, self.activation).t()
            if output_final_state:
                finals.append(torch.cat([state, xs], dim=-1)[:, -W:])
        if residual is not None:
            y = y + residual.float()
        final_state = torch.stack(finals).to(x.dtype) if output_final_state else None
        return y.to(x.dtype), final_state

    def step(self, x, residual, cache, output_final_state=False, cu_seqlens=None):
        return self.forward(x, residual=residual, cache=cache, output_final_state=output_final_state,
                            cu_seqlens=cu_seqlens)

    @property
    def state_size(self) -> int:
        return self.hidden_size * self.kernel_size
