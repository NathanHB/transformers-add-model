"""The attention-bias classes of `xformers.ops.fmha.attn_bias` that BLT uses, as dense boolean masks.

`materialize((q_len, k_len))` returns a [q_len, k_len] bool tensor (True = may attend), following xformers:
  - LowerTriangularMask: causal, aligned top-left (query i sees keys j <= i).
  - LowerTriangularFromBottomRightMask: causal, aligned bottom-right (j <= i + k_len - q_len).
  - LocalAttentionFromBottomRightMask(window_left, window_right): -window_left <= j - (i + k_len - q_len) <= window_right.
  - BlockDiagonalCausalMask.from_seqlens(q_seqlen): the (flattened) sequence is split into blocks of the given
    lengths; causal attention inside each block, none across blocks. `.make_local_attention(w)` additionally
    restricts each query to the last w keys of its block, itself included (i - w < j <= i).
"""

import torch


class AttentionBias:
    def materialize(self, shape, device=None):
        raise NotImplementedError


class LowerTriangularMask(AttentionBias):
    def materialize(self, shape, device=None):
        q, k = shape
        return torch.ones(q, k, dtype=torch.bool, device=device).tril()


class LowerTriangularFromBottomRightMask(AttentionBias):
    def materialize(self, shape, device=None):
        q, k = shape
        return torch.ones(q, k, dtype=torch.bool, device=device).tril(diagonal=k - q)


class LocalAttentionFromBottomRightMask(AttentionBias):
    def __init__(self, window_left, window_right):
        self.window_left, self.window_right = window_left, window_right

    def materialize(self, shape, device=None):
        q, k = shape
        i = torch.arange(q, device=device)[:, None] + (k - q)
        j = torch.arange(k, device=device)[None, :]
        return (j - i >= -self.window_left) & (j - i <= self.window_right)


class BlockDiagonalMask(AttentionBias):
    def __init__(self, q_seqlen, kv_seqlen=None, causal=False, window=None):
        self.q_seqlen = list(q_seqlen)
        self.kv_seqlen = list(kv_seqlen) if kv_seqlen is not None else self.q_seqlen
        self.causal, self.window = causal, window

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)

    def materialize(self, shape, device=None):
        q, k = shape
        assert sum(self.q_seqlen) == q and sum(self.kv_seqlen) == k, (shape, self.q_seqlen, self.kv_seqlen)
        qb = torch.repeat_interleave(torch.arange(len(self.q_seqlen), device=device),
                                     torch.tensor(self.q_seqlen, device=device))
        kb = torch.repeat_interleave(torch.arange(len(self.kv_seqlen), device=device),
                                     torch.tensor(self.kv_seqlen, device=device))
        mask = qb[:, None] == kb[None, :]
        if self.causal:
            # position inside the block, aligned top-left
            qs = torch.tensor([0] + self.q_seqlen[:-1], device=device).cumsum(0)
            ks = torch.tensor([0] + self.kv_seqlen[:-1], device=device).cumsum(0)
            qi = torch.arange(q, device=device) - qs[qb]
            kj = torch.arange(k, device=device) - ks[kb]
            mask &= kj[None, :] <= qi[:, None]
            if self.window is not None:
                mask &= kj[None, :] > qi[:, None] - self.window
        return mask


class BlockDiagonalCausalMask(BlockDiagonalMask):
    def __init__(self, q_seqlen, kv_seqlen=None, causal=True, window=None):
        super().__init__(q_seqlen, kv_seqlen, causal=True, window=window)

    def make_local_attention(self, window_size):
        return BlockDiagonalCausalLocalAttentionMask(self.q_seqlen, self.kv_seqlen, window=window_size)


class BlockDiagonalCausalLocalAttentionMask(BlockDiagonalCausalMask):
    pass
