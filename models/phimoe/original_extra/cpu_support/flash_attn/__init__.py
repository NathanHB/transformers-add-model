"""Import-only CPU stand-in for the `flash_attn` package (flash-attention needs CUDA).

The released Phi-3.5-MoE remote code (`modeling_phimoe.py`) imports
`flash_attn.layers.rotary.RotaryEmbedding` at module level but never uses it, and imports the flash-attention
kernels only when `is_flash_attn_2_available()` is true. This package installs no distribution metadata, so
transformers reports flash-attention as unavailable and the remote code uses its eager (or sdpa) attention.
Nothing here computes anything: every entry point raises if it is called.
"""

__version__ = "0.0.0+cpu-stand-in"


def _unavailable(*args, **kwargs):
    raise NotImplementedError("flash_attn CPU stand-in: flash-attention kernels are not available; "
                              "build the model with attn_implementation='eager'")


flash_attn_func = _unavailable
flash_attn_varlen_func = _unavailable
