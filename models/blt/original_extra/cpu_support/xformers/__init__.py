"""CPU stand-in for the parts of xformers that BLT's model code uses (xformers itself is CUDA-only).

`xformers.ops.fmha.memory_efficient_attention` and the attention-bias classes BLT builds masks with
(`LowerTriangularMask`, `BlockDiagonalCausalMask.from_seqlens(...).make_local_attention(w)`,
`LocalAttentionFromBottomRightMask`) are reimplemented here with dense masks and
`torch.nn.functional.scaled_dot_product_attention`, following xformers' documented semantics. Same math, slower.
"""

import torch

# bytelatent/distributed.py lists `torch.ops.xformers_flash.flash_fwd.default` (an op real xformers registers) among
# the ops selective activation checkpointing keeps; declare it so that import works. It is never called on CPU.
_lib = torch.library.Library("xformers_flash", "DEF")
_lib.define("flash_fwd(Tensor query) -> Tensor")
