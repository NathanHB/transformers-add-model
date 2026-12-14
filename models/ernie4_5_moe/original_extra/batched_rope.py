"""Let the ERNIE-4.5 MoE remote code run batched `generate` (position_ids with a batch dimension).

The remote code's `apply_rotary_pos_emb` (`modeling_ernie4_5_moe.py`) builds cos/sin of shape
(batch, seq, head_dim) and multiplies them into q/k of shape (batch, heads, seq, head_dim) without inserting the
head dimension. A forward pass without `position_ids` uses positions of shape (1, seq), so cos/sin broadcast
correctly. `generate` passes per-row `position_ids` of shape (batch, seq) and then crashes for batch > 1 (or, if
batch == heads, silently mixes rows). This inserts the head dimension (`unsqueeze(unsqueeze_dim)`), which changes
nothing for positions of batch 1, on the loaded remote-code module, without editing the files:

    import sys; sys.path.insert(0, "/app/original")
    from batched_rope import batched_rope
    model = AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)   # or from_config
    batched_rope(model)
"""

import inspect
import sys

OLD = ("    sin_pos = torch.stack([sin, sin], dim=-1).reshape(*sin.shape[:-1],-1)\n"
       "    cos_pos = torch.stack([cos, cos], dim=-1).reshape(*sin.shape[:-1],-1)\n")
NEW = ("    sin_pos = torch.stack([sin, sin], dim=-1).reshape(*sin.shape[:-1],-1).unsqueeze(unsqueeze_dim)\n"
       "    cos_pos = torch.stack([cos, cos], dim=-1).reshape(*sin.shape[:-1],-1).unsqueeze(unsqueeze_dim)\n")


def batched_rope(model):
    module = sys.modules[type(model).__module__]
    src = inspect.getsource(module.apply_rotary_pos_emb)
    patched = src.replace(OLD, NEW)
    assert patched != src, "apply_rotary_pos_emb changed: update batched_rope"
    exec(compile(patched, module.__file__, "exec"), module.__dict__)
    return model
