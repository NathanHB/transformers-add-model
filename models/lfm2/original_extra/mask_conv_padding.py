"""Make a loaded LFM2 remote-code model zero the padded positions before its short convolutions.

The released remote code (`modeling_lfm2.py`) never looks at `attention_mask` in its conv layers
(`LFM2ShortConv.slow_forward` ignores it), so on a left-padded batch the pad positions leak into the first
real tokens' conv windows. The transformers convention for convolution / state-space layers is to zero the
padded positions' states before them (`apply_mask_to_padding_states`). This patches a loaded model to do that,
so its left-padded runs can be compared with an implementation that follows the convention. Unpadded runs and
cached decoding steps are unchanged.

    import sys; sys.path.insert(0, "/app/original")
    from mask_conv_padding import mask_conv_padding
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    mask_conv_padding(model)
"""


def mask_conv_padding(model):
    inner = model.model
    state = {"mask": None}
    forward = inner.forward

    def model_forward(*args, attention_mask=None, **kwargs):
        state["mask"] = attention_mask
        try:
            return forward(*args, attention_mask=attention_mask, **kwargs)
        finally:
            state["mask"] = None

    inner.forward = model_forward

    for module in inner.modules():
        if type(module).__name__ != "LFM2ShortConv":
            continue
        slow_forward = module.slow_forward

        def masked_slow_forward(x, cache_params=None, cache_position=None, attention_mask=None, _f=slow_forward):
            mask = state["mask"]
            # a 2D padding mask over exactly these positions (prefill / full forward), not a decoding step
            if mask is not None and mask.dim() == 2 and min(mask.shape) > 1 and mask.shape[1] == x.shape[1]:
                x = (x * mask[:, :, None]).to(x.dtype)
            return _f(x, cache_params, cache_position, attention_mask)

        module.slow_forward = masked_slow_forward
    return model
