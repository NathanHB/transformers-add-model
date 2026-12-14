"""CPU stand-in for the parts of `fla` (flash-linear-attention, `fla-core` 0.4.0) that Kimi Linear's remote code
(`modeling_kimi.py`) imports. The real package is Triton kernels (GPU only); this one is plain PyTorch with the same
import paths, signatures and semantics, written from the fla-core 0.4.0 kernels and their own torch references
(`fla/ops/kda/naive.py`, `kda_gate_ref`):

  fla.modules             FusedRMSNormGated, ShortConvolution
  fla.ops.kda             chunk_kda, fused_recurrent_kda
  fla.ops.kda.gate        fused_kda_gate
  fla.ops.utils.index     prepare_cu_seqlens_from_mask, prepare_lens_from_mask
  fla.utils               tensor_cache

Everything is computed in float32 (as the kernels do) and is inference only (no backward). Varlen inputs
(`cu_seqlens`, batch 1, sequences concatenated) are handled sequence by sequence, like the kernels.

Use it by putting the directory that contains this package on the path, e.g.
    PYTHONPATH=/app/original/cpu_support /opt/original/venv/bin/python your_script.py
"""

__version__ = "0.4.0+cpu"
