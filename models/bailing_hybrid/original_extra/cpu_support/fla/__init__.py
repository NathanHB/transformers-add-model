"""CPU stand-in for the parts of `fla` (flash-linear-attention, `fla-core` 0.5.2, the last release before the
checkpoint's remote code was pinned) that Ling-3.0-flash's remote code (`modeling_bailing_moe_v3.py`) imports. The
real package is Triton kernels (GPU only); this one is plain PyTorch with the same import paths, signatures and
semantics, written from the fla-core 0.5.2 kernels and their own torch references (`fla/ops/kda/naive.py`,
`naive_kda_gate`, `naive_kda_lowerbound_gate`):

  fla.modules                              FusedRMSNormGated, ShortConvolution
  fla.ops.kda                              chunk_kda, fused_recurrent_kda (with the in-kernel gate:
                                           `use_gate_in_kernel`, `A_log`, `dt_bias`, `lower_bound`, `safe_gate`)
  fla.ops.utils.index                      prepare_cu_seqlens_from_mask, prepare_lens_from_mask
  fla.utils                                tensor_cache
  fla.ops.simple_gla.chunk / .fused_recurrent   chunk_simple_gla, fused_recurrent_simple_gla: imported by the
                                           remote code but never called; they raise if they are.

Everything is computed in float32 (as the kernels do; float64 inputs stay float64, see `fla.utils.compute_dtype`)
and is inference only (no backward). Varlen inputs
(`cu_seqlens`, batch 1, sequences concatenated) are handled sequence by sequence, like the kernels.

Use it by putting the directory that contains this package on the path, e.g.
    PYTHONPATH=/app/original/cpu_support /opt/original/venv/bin/python your_script.py
"""

__version__ = "0.5.2+cpu"
