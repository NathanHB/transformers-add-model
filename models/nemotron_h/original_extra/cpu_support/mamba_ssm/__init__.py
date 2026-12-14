"""CPU stand-in for the parts of `mamba_ssm` (mamba-ssm 2.2.x, state-spaces/mamba) that Nemotron-H's remote code
(`modeling_nemotron_h.py`) imports. The real package is Triton/CUDA kernels (GPU only); this one is plain PyTorch
with the same import paths, signatures and semantics, written from mamba_ssm's own torch references
(`ops/triton/layernorm_gated.py: rms_norm_ref`, `modules/ssd_minimal.py: ssd_minimal_discrete`,
`ops/triton/selective_state_update.py: selective_state_update_ref`, `ops/triton/ssd_combined.py:
mamba_split_conv1d_scan_ref`):

  mamba_ssm.ops.triton.layernorm_gated         rmsnorm_fn, RMSNorm   (gated RMSNorm, optional group_size)
  mamba_ssm.ops.triton.ssd_combined            mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
  mamba_ssm.ops.triton.selective_state_update  selective_state_update (one decoding step)

and next to it `causal_conv1d` (causal_conv1d_fn, causal_conv1d_update).

Inference only (no backward). Computations run in float32 like the kernels, outputs are cast back to the input
dtype. Varlen (`seq_idx`, `cu_seqlens`) is not supported: Nemotron-H's remote code always passes `seq_idx=None`.

Note: on a machine without CUDA, transformers' `is_mamba_2_ssm_available()` / `is_causal_conv1d_available()` are
False, so the remote code only uses `rmsnorm_fn` (in `MambaRMSNormGated`) and runs its own `torch_forward` for the
Mamba2 mixer. `nemotron_h_cpu.install(kernel_path=True)` (next to this package) runs the release's GPU code path
(`cuda_kernels_forward`) on CPU with these stand-ins instead.

Use it by putting the directory that contains this package on the path, e.g.
    PYTHONPATH=/app/original/cpu_support /opt/original/venv/bin/python your_script.py
"""

__version__ = "2.2.6+cpu"
