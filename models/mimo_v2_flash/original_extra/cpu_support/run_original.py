"""Run the released MiMo-V2-Flash remote code on CPU (eager attention), unchanged.

The remote code's attention calls its own `eager_attention_forward(..., position_ids=..., sinks=...)`, but that
function takes no `position_ids` (or `**kwargs`), so the eager path raises a TypeError under every transformers
version; upstream ran it with flash attention. SDPA would silently drop the attention sinks, so eager is the only
correct CPU path. `patch_eager` wraps the module's function to drop the extra argument; nothing else changes.

  /opt/original/venv/bin/python run_original.py <model_dir> [config overrides as JSON]

  from run_original import build, patch_eager
  model = build("/app/original/MiMo-V2-Flash", {"hidden_size": 64, ...})   # random weights, eager, float32
"""

import json
import sys

import torch


def patch_eager(model):
    """Make the remote module's eager attention accept (and ignore) the `position_ids` it is called with."""
    module = sys.modules[type(model).__module__]
    fn = module.eager_attention_forward
    if getattr(fn, "_drops_position_ids", False):
        return model

    def eager_attention_forward(*args, position_ids=None, **kwargs):
        return fn(*args, **kwargs)

    eager_attention_forward._drops_position_ids = True
    module.eager_attention_forward = eager_attention_forward
    return model


def build(model_dir, overrides=None, seed=0):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True, **(overrides or {}))
    config._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.float32)
    model.config._attn_implementation = "eager"
    return patch_eager(model).eval()


if __name__ == "__main__":
    overrides = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    model = build(sys.argv[1], overrides)
    ids = torch.randint(0, model.config.vocab_size, (1, 16))
    with torch.no_grad():
        print(model(ids).logits.log_softmax(-1)[0, -1, :5])
