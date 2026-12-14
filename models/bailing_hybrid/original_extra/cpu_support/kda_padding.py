"""Make the Ling-3.0-flash remote code honour the attention mask (padding) in its KDA (linear-attention) layers.

The released `BailingMoeV3KimiDeltaAttention.forward` (`modeling_bailing_moe_v3.py`) starts with

    attention_mask = None

so the 2D padding mask its decoder layer passes in is discarded: on a left-padded batch the pad tokens flow
through the short convolutions and into the recurrent state, and the real tokens of a padded row get different
outputs than the same tokens unpadded. (The softmax/MLA layers do mask padding.) The code right after that line is
the remote code's own padding path, which never runs as released: it unpads the batch with `_get_unpad_data`
(every sequence then starts from a zero conv window and a zero recurrent state) and runs the fla kernels on
`cu_seqlens`. `install()` removes that one line, on the loaded remote-code module, without editing the files, so
that path runs. Nothing else changes: unpadded inputs give exactly the same results either way.

    import sys; sys.path.insert(0, "/app/original/cpu_support")
    import kda_padding; kda_padding.install()      # before (or after) loading the model with trust_remote_code
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

`install(False)` (or not calling it) keeps the released behaviour.
"""

import inspect
import sys
import textwrap

LINE = "attention_mask = None"
MODULE_SUFFIX = "modeling_bailing_moe_v3"


def patch_module(module, enable=True):
    cls = getattr(module, "BailingMoeV3KimiDeltaAttention", None)
    if cls is None:
        return
    if not hasattr(cls, "_released_forward"):
        cls._released_forward = cls.forward
    if not enable:
        cls.forward = cls._released_forward
        return
    if getattr(cls.forward, "_kda_padding", False):
        return
    src = textwrap.dedent(inspect.getsource(cls._released_forward))
    lines = src.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.strip() == LINE]
    assert len(hits) == 1, "BailingMoeV3KimiDeltaAttention.forward changed: update kda_padding.py"
    del lines[hits[0]]
    namespace = {}
    exec(compile("".join(lines), module.__file__, "exec"), module.__dict__, namespace)
    forward = namespace["forward"]
    forward._kda_padding = True
    cls.forward = forward


def install(enable=True):
    """Patch the remote module now if it's loaded, and every time transformers loads it (trust_remote_code)."""
    from transformers import dynamic_module_utils as dmu

    for name, module in list(sys.modules.items()):
        if name.startswith("transformers_modules.") and name.endswith(MODULE_SUFFIX):
            patch_module(module, enable)
    if getattr(dmu.get_class_in_module, "_kda_padding", None) is not None:
        dmu.get_class_in_module._kda_padding = enable
        return
    original = dmu.get_class_in_module

    def get_class_in_module(class_name, module_path, *args, **kwargs):
        cls = original(class_name, module_path, *args, **kwargs)
        module = sys.modules[cls.__module__]
        if module.__name__.endswith(MODULE_SUFFIX):
            patch_module(module, get_class_in_module._kda_padding)
        return cls

    get_class_in_module._kda_padding = enable
    dmu.get_class_in_module = get_class_in_module
