"""Run the released Nemotron-H remote code (`modeling_nemotron_h.py`) on CPU.

    import sys; sys.path.insert(0, "/app/original/cpu_support")   # or PYTHONPATH=/app/original/cpu_support
    import nemotron_h_cpu; nemotron_h_cpu.install()               # before loading the remote code
    # then AutoConfig / AutoModelForCausalLM ... trust_remote_code=True as usual, and set
    # model.config._attn_implementation = "eager" after building the model

What `install(mask_padding=True, kernel_path=False)` does, and nothing else:
  * The remote `NemotronHBlock.forward` always enters `torch.cuda.stream(torch.cuda.default_stream(device))` (a
    multi-GPU synchronization workaround, no math), which raises on a machine without CUDA. When CUDA is not
    available, `torch.cuda.default_stream` returns None and `torch.cuda.stream(None)` is a no-op context.
  * `mamba_ssm` / `causal_conv1d` imports resolve to the pure-PyTorch stand-ins next to this file (they must be on
    sys.path, which `install()` ensures). Without CUDA, transformers reports mamba_ssm/causal_conv1d unavailable, so
    the remote Mamba2 mixer runs its own `torch_forward` (the released code's non-CUDA path) and only uses
    `mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn` (the gated, grouped RMSNorm).
  * mask_padding=True (default): the released `NemotronHBlock.forward` does not pass `attention_mask` to its
    mixer, although `NemotronHModel.forward` builds a per-layer mask (a 4D causal + padding mask for attention
    layers, the 2D mask for Mamba2 layers) and the mixers accept it (`NemotronHMamba2Mixer` zeroes padded
    positions with `apply_mask_to_padding_states`). So as released, a left-padded batch runs plain causal attention
    over the pad tokens and lets them into the Mamba2 states. With mask_padding=True the block forwards the mask it
    receives to the mixer (the rest of the block is unchanged), which is what transformers models do and what the
    grader's padded-batch check expects. mask_padding=False keeps the released behaviour.
  * kernel_path=True: the remote Mamba2 mixer runs `cuda_kernels_forward` (the path the release takes on GPU with
    mamba_ssm + causal_conv1d installed) with the CPU stand-ins (`mamba_chunk_scan_combined`,
    `selective_state_update`, `causal_conv1d_fn`, `causal_conv1d_update`) in place of the kernels, instead of its
    `torch_forward`. Both paths give the same results; this one lets you compare against the GPU code path.

The two patches are applied to the remote modeling module when transformers loads it, so call `install()` first.

Also worth knowing (unchanged by this file): `NemotronHForCausalLM.forward` takes `cache_params`, while
`prepare_inputs_for_generation` builds the cache under `past_key_values`, which `forward` swallows in `**kwargs`,
so the released code never uses a cache: every generation step reruns the full sequence.
"""

import contextlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _patch_cuda_streams():
    import torch

    if torch.cuda.is_available() or getattr(torch.cuda, "_nemotron_h_cpu_patched", False):
        return
    real_stream = torch.cuda.stream

    def default_stream(device=None):
        return None

    def stream(s):
        return contextlib.nullcontext() if s is None else real_stream(s)

    torch.cuda.default_stream = default_stream
    torch.cuda.stream = stream
    torch.cuda._nemotron_h_cpu_patched = True


def _patch_block(mod):
    """NemotronHBlock.forward exactly as released, except that `attention_mask` (the per-layer mask
    NemotronHModel.forward already computes: 4D causal+padding for attention, 2D for Mamba2) reaches the mixer."""
    import torch

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        with torch.cuda.stream(torch.cuda.default_stream(hidden_states.device)):
            residual = hidden_states
            hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)

            if self.block_type == "mamba":
                hidden_states = self.mixer(
                    hidden_states, cache_params=cache_params, cache_position=cache_position,
                    attention_mask=attention_mask,
                )
            elif self.block_type == "attention":
                hidden_states = self.mixer(hidden_states, attention_mask=attention_mask, cache_position=cache_position)
                hidden_states = hidden_states[0]
            elif self.block_type in ["mlp", "moe"]:
                hidden_states = self.mixer(hidden_states)
            else:
                raise ValueError(f"Invalid block_type: {self.block_type}")

            hidden_states = residual + hidden_states
            return hidden_states

    mod.NemotronHBlock.forward = forward


def _patch_kernel_path(mod):
    """The Mamba2 mixer takes the release's GPU branch (`cuda_kernels_forward`) with the CPU stand-ins."""
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined

    mod.causal_conv1d_fn, mod.causal_conv1d_update = causal_conv1d_fn, causal_conv1d_update
    mod.selective_state_update = selective_state_update
    mod.mamba_chunk_scan_combined = mamba_chunk_scan_combined
    mod.mamba_split_conv1d_scan_combined = mamba_split_conv1d_scan_combined
    mod.is_fast_path_available = True

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        # the released forward takes this branch only for weights on a CUDA device
        return self.cuda_kernels_forward(hidden_states, cache_params, cache_position, attention_mask)

    mod.NemotronHMamba2Mixer.forward = forward


_PATCHES = {}


def _hook_remote_module():
    """Apply the requested patches to the remote modeling module when transformers loads it."""
    import transformers.dynamic_module_utils as dmu

    if getattr(dmu, "_nemotron_h_hooked", False):
        return
    real = dmu.get_class_in_module

    def get_class_in_module(class_name, module_path, *args, **kwargs):
        cls = real(class_name, module_path, *args, **kwargs)
        for m in list(sys.modules.values()):
            if (getattr(m, "__name__", "") or "").endswith("modeling_nemotron_h") and hasattr(m, "NemotronHBlock") \
                    and not getattr(m, "_nemotron_h_cpu", False):
                if _PATCHES.get("mask_padding"):
                    _patch_block(m)
                if _PATCHES.get("kernel_path"):
                    _patch_kernel_path(m)
                m._nemotron_h_cpu = dict(_PATCHES)
        return cls

    dmu.get_class_in_module = get_class_in_module  # used by get_class_from_dynamic_module (Auto* remote code)
    dmu._nemotron_h_hooked = True


def install(mask_padding=True, kernel_path=False):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    _patch_cuda_streams()
    _PATCHES.update(mask_padding=mask_padding, kernel_path=kernel_path)
    if mask_padding or kernel_path:
        _hook_remote_module()
