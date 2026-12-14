"""CPU `xformers.ops.fmha`: the submodules CWM imports (`dispatch`, `attn_bias`, `flash3`) and `merge_attentions`."""

from . import attn_bias, dispatch, flash3  # noqa: F401


def merge_attentions(*args, **kwargs):
    """Merges partial attentions by their log-sum-exp. fastgen calls it only for MLA models (kv_lora_rank > 0)
    and tensor-parallel MLA decoding; CWM uses GQA, so it is not provided on CPU."""
    raise NotImplementedError("merge_attentions is only used by fastgen's MLA path, which CWM doesn't use")
