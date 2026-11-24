"""Run the Hunyuan-A13B remote code the way the model is served: every token routed to its top-k experts.

The remote code's MoE gate (`topkgating` in `modeling_hunyuan.py`) applies a Switch-transformer expert capacity:
tokens routed to an expert beyond max(topk, topk * tokens // experts) are dropped (`moe_drop_tokens` is never
read), so a token's output depends on the rest of the batch. That's training-time routing left in the inference
code. This lifts the capacity to the number of tokens, on the loaded remote-code module, without editing the files:

    import sys; sys.path.insert(0, "/app/original")
    from no_capacity_drop import no_capacity_drop
    model = AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)   # or from_config
    no_capacity_drop(model)
"""

import inspect
import sys


def no_capacity_drop(model):
    module = sys.modules[type(model.model.layers[0].mlp.gate).__module__]
    src = inspect.getsource(module.topkgating)
    patched = src.replace("expert_capacity = max(topk, topk * gates.shape[0] // gates.shape[1])",
                          "expert_capacity = gates.shape[0]")
    assert patched != src, "topkgating changed: update no_capacity_drop"
    exec(compile(patched, module.__file__, "exec"), module.__dict__)
    return model
