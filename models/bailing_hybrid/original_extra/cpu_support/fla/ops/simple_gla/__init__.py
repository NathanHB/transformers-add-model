"""`fla.ops.simple_gla`: Ling-3.0-flash's remote code imports `chunk_simple_gla` and `fused_recurrent_simple_gla` at
module level but never calls them, so this CPU stand-in only provides the names (they raise if called)."""

from .chunk import chunk_simple_gla
from .fused_recurrent import fused_recurrent_simple_gla

__all__ = ["chunk_simple_gla", "fused_recurrent_simple_gla"]
