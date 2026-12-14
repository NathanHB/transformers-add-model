"""CPU stand-in for the parts of xformers that CWM's model and inference code use (xformers itself is CUDA-only).

Used by `cwm/model/transformer.py` (`from xformers.ops import fmha`, `fmha.dispatch._USE_FLASH_ATTENTION_3`) and
`cwm/fastgen/forward.py`:

  - `xformers.ops.fmha.flash3.mha_fwd`: FlashAttention-3 varlen forward (packed queries, paged or packed keys,
    causal with bottom-right alignment, sliding window via `window_left`), here with dense masks in float32;
  - `xformers.ops.fmha.attn_bias.PagedBlockDiagonalCausalWithOffsetPaddedKeysMask.from_seqlens`: only the
    sequence-length bookkeeping fastgen reads (`q_seqinfo`, `k_seqinfo`, `block_tables`, `page_size`);
  - `xformers.ops.rmsnorm.rms_norm`: RMSNorm computed in float32, cast back to the input dtype;
  - `xformers.ops.fmha.merge_attentions`: only used by fastgen's MLA path (not CWM's): not implemented.

Same math as the CUDA kernels, following their documented semantics; slower.
"""
