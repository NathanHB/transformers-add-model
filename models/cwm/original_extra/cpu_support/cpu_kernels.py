"""CPU versions of CWM's Triton kernels (`cwm/fastgen/kernels/`: Triton has no CPU backend), written from the kernels'
source and with the same signatures; run_original.py installs this module as `cwm.fastgen.kernels`.

  - apply_rope(x, pos, freqs): in place on x [N, H, D]; rotates the *interleaved* pairs (x[..., 2i], x[..., 2i+1])
    by the angle pos[n] * freqs[i], computed in float32 (rope.py's rope_kernel; approx_trigo is ignored);
  - paged_memcpy(src, dst, page_tbl, dst_pos, dst_shard, src_batch, batch_size, page_size): in place, row n of src
    goes to logical row dst_pos[n] of the paged dst, i.e. physical row
    page_tbl[b, pos // page_size] * page_size + pos % page_size with b = src_batch[n] (or n);
  - rmsnorm(x, w, eps): x * rsqrt(mean(x^2) + eps) * w in float32 (not used by forward.py, which uses xformers').
"""

import torch


def apply_rope(x: torch.Tensor, pos: torch.Tensor, freqs: torch.Tensor, approx_trigo: bool = False) -> None:
    if x.ndim != 3 or freqs.ndim != 1 or freqs.shape[0] * 2 != x.shape[-1] or pos.shape[0] != x.shape[0]:
        raise ValueError(f"bad shapes {x.shape=} {pos.shape=} {freqs.shape=}")
    angles = pos.float()[:, None, None] * freqs.float()[None, None, :]  # [N, 1, D/2]
    sin, cos = torch.sin(angles), torch.cos(angles)
    re, im = x[..., 0::2].float().clone(), x[..., 1::2].float().clone()  # copies: x is updated in place below
    x[..., 0::2] = (re * cos - im * sin).to(x.dtype)
    x[..., 1::2] = (im * cos + re * sin).to(x.dtype)


def paged_memcpy(src, dst, page_tbl, dst_pos, dst_shard, src_batch, batch_size, page_size) -> None:
    n = src.shape[0] if batch_size is None else min(src.shape[0], int(batch_size))
    idx, rows = [], []
    for e in range(n):
        p = int(dst_pos[e])
        if dst_shard is not None and dst_shard[1] > 1:
            if p % dst_shard[1] != dst_shard[0]:
                continue
            p //= dst_shard[1]
        b = e if src_batch is None else int(src_batch[e])
        idx.append(int(page_tbl[b, p // page_size]) * page_size + p % page_size)
        rows.append(e)
    if rows:
        dst[torch.tensor(idx)] = src[torch.tensor(rows)]


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
