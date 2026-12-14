"""CPU `xformers.ops.fmha.attn_bias`: the paged block-diagonal causal mask fastgen builds, reduced to the sequence
bookkeeping it reads. The mask itself (causal from the bottom right, per sequence) is applied by flash3.mha_fwd.

    bias = PagedBlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens(q_seqlen, kv_seqlen, block_tables, page_size)
    bias.q_seqinfo.seqstart       # int32 [B+1] cumulative query lengths (packed queries); .seqstart_py, .max_seqlen
    bias.k_seqinfo.seqlen         # int32 [B] keys per sequence (writable: fastgen's decoding updates it in place)
    bias.k_seqinfo.seqlen_py, .max_seqlen, .padding (= block_tables.shape[1] * page_size)
    bias.block_tables, bias.page_size
"""

import torch


class _SeqLenInfo:
    """Packed sequences: seqstart[i]..seqstart[i+1] are sequence i's rows."""

    def __init__(self, seqlen: list[int]):
        self.seqlen_py = list(seqlen)
        self.seqstart_py = [0]
        for n in seqlen:
            self.seqstart_py.append(self.seqstart_py[-1] + n)
        self.seqstart = torch.tensor(self.seqstart_py, dtype=torch.int32)
        self.seqlen = torch.tensor(self.seqlen_py, dtype=torch.int32)
        self.max_seqlen = max(seqlen) if seqlen else 0
        self.min_seqlen = min(seqlen) if seqlen else 0

    def to(self, device):
        self.seqstart = self.seqstart.to(device)
        self.seqlen = self.seqlen.to(device)
        return self


class _PaddedSeqLenInfo(_SeqLenInfo):
    """Keys stored with a fixed `padding` per sequence; seqlen[i] of them are used."""

    def __init__(self, seqlen: list[int], padding: int):
        super().__init__(seqlen)
        self.padding = padding
        self.seqstart_py = [i * padding for i in range(len(seqlen) + 1)]
        self.seqstart = torch.tensor(self.seqstart_py, dtype=torch.int32)


class PagedBlockDiagonalCausalWithOffsetPaddedKeysMask:
    """Per sequence i: q_seqlen[i] queries (packed) attend causally, aligned to the bottom right, to kv_seqlen[i]
    keys stored in pages of `page_size` rows given by block_tables[i]."""

    def __init__(self, q_seqinfo, k_seqinfo, block_tables, page_size):
        self.q_seqinfo = q_seqinfo
        self.k_seqinfo = k_seqinfo
        self.block_tables = block_tables
        self.page_size = page_size

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen, block_tables: torch.Tensor, page_size: int, device=None):
        assert len(q_seqlen) == len(kv_seqlen) == block_tables.shape[0], (len(q_seqlen), len(kv_seqlen))
        q = _SeqLenInfo(q_seqlen)
        k = _PaddedSeqLenInfo(kv_seqlen, padding=block_tables.shape[1] * page_size)
        if device is not None:
            q.to(device)
            k.to(device)
        return cls(q, k, block_tables, page_size)
