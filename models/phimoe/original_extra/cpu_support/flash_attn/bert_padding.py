"""Stand-in for `flash_attn.bert_padding` (only imported when flash-attention is available)."""
from . import _unavailable as index_first_axis, _unavailable as pad_input, _unavailable as unpad_input  # noqa: F401
