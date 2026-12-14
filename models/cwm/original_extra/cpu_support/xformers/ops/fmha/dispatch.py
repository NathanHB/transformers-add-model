"""CPU `xformers.ops.fmha.dispatch`: `cwm/model/transformer.py` sets `_USE_FLASH_ATTENTION_3 = True` on import (it
selects xformers' FA3 backend on GPU). Nothing to dispatch on CPU: flash3.mha_fwd is called directly."""

_USE_FLASH_ATTENTION_3 = False
