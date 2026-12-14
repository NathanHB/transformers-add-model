"""Sequence-length helpers from `fla.ops.utils.index` (fla-core 0.5.2); these are plain torch upstream too."""

from typing import Optional

import torch
import torch.nn.functional as F

from fla.utils import tensor_cache


@tensor_cache
def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return cu_seqlens[1:] - cu_seqlens[:-1]


@tensor_cache
def prepare_lens_from_mask(mask: torch.BoolTensor) -> torch.LongTensor:
    return mask.sum(dim=-1, dtype=torch.int32)


@tensor_cache
def prepare_cu_seqlens_from_lens(lens: torch.LongTensor, dtype: Optional[torch.dtype] = torch.int32) -> torch.LongTensor:
    return F.pad(lens.cumsum(dim=0, dtype=dtype), (1, 0))


@tensor_cache
def prepare_cu_seqlens_from_mask(mask: torch.BoolTensor, dtype: Optional[torch.dtype] = torch.int32) -> torch.LongTensor:
    return prepare_cu_seqlens_from_lens(prepare_lens_from_mask(mask), dtype)
