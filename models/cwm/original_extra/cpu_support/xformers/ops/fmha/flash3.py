"""CPU `xformers.ops.fmha.flash3.mha_fwd`: FlashAttention-3's varlen forward, with dense masks in float32.

    out, lse = mha_fwd(query, key, value, cu_seqlens_q, cu_seqlens_k, seqused_k, leftpad_k, max_seqlen_q,
                       max_seqlen_k, p, softmax_scale, is_causal, window_left=-1, window_right=-1, block_table=None)

  - query: [total_q, H, D], sequences packed, sequence b is rows cu_seqlens_q[b]:cu_seqlens_q[b+1];
  - key/value: packed [total_k, Hkv, D] (sequence b is cu_seqlens_k[b]:cu_seqlens_k[b+1]) or, with `block_table`
    [B, pages], paged [num_pages, page_size, Hkv, D] (sequence b is the pages block_table[b], concatenated);
    `seqused_k[b]`, when given, is how many of sequence b's keys are used (the first ones);
  - GQA: query head h uses key/value head h // (H // Hkv);
  - masking per sequence, with Lq queries and Lk keys, aligned to the bottom right (query i sits at key position
    i + Lk - Lq): `is_causal` keeps keys j <= that position; window_left >= 0 also drops keys
    j < position - window_left; window_right >= 0 drops keys j > position + window_right (-1: no limit);
  - returns out [total_q, H, Dv] in query's dtype and lse [H, total_q] (float32; -inf and 0 output for a query
    with no key).
"""

import torch


def mha_fwd(query, key, value, cu_seqlens_q, cu_seqlens_k, seqused_k, leftpad_k, max_seqlen_q, max_seqlen_k,
            p=0.0, softmax_scale=None, is_causal=False, window_left=-1, window_right=-1, block_table=None,
            **unused):
    if p:
        raise NotImplementedError("dropout")
    if leftpad_k is not None:
        raise NotImplementedError("leftpad_k")
    H, D = query.shape[1], query.shape[2]
    scale = D ** -0.5 if softmax_scale is None else softmax_scale
    cq = [int(v) for v in cu_seqlens_q.tolist()]
    outs, lses = [], []
    for b in range(len(cq) - 1):
        q = query[cq[b]:cq[b + 1]].float()  # [Lq, H, D]
        if block_table is not None:
            pages = block_table[b].long()
            k = key[pages].flatten(0, 1)
            v = value[pages].flatten(0, 1)
        else:
            s, e = int(cu_seqlens_k[b]), int(cu_seqlens_k[b + 1])
            k, v = key[s:e], value[s:e]
        if seqused_k is not None:
            n = int(seqused_k[b])
            k, v = k[:n], v[:n]
        k, v = k.float(), v.float()
        rep = H // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        Lq, Lk = q.shape[0], k.shape[0]
        pos = torch.arange(Lq)[:, None] + (Lk - Lq)
        j = torch.arange(Lk)[None, :]
        keep = torch.ones(Lq, Lk, dtype=torch.bool)
        if is_causal:
            keep &= j <= pos
        if window_right is not None and window_right >= 0:
            keep &= j <= pos + window_right
        if window_left is not None and window_left >= 0:
            keep &= j >= pos - window_left
        scores = torch.einsum("qhd,khd->hqk", q, k) * scale
        scores = scores.masked_fill(~keep, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)  # [H, Lq]
        probs = torch.exp(scores - lse[..., None]).nan_to_num(0.0)
        outs.append(torch.einsum("hqk,khd->qhd", probs, v))
        lses.append(lse)
    return torch.cat(outs).to(query.dtype), torch.cat(lses, dim=1)
