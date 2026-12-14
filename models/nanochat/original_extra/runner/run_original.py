"""Run nanochat's own GPT (`../nanochat/nanochat/gpt.py`) on CPU, float32, from a small config: build it from
nanochat's own classes (GPTConfig, GPT), load a state dict, and get log-probabilities and greedy generations.
Run it with /opt/original/venv/bin/python.

    from run_original import build, load, save, logprobs, generate
    gpt = build({"vocab_size": 512, "n_layer": 2, "n_head": 4, "n_kv_head": 2, "n_embd": 64, "sequence_len": 2048})
    load(gpt, "w.safetensors")             # or a dict; nanochat's names (below), strict
    lp = logprobs(gpt, input_ids)          # [batch, seq, vocab] float32 log-probabilities
    new = generate(gpt, prompt_ids, 20)    # [batch, 20] greedy tokens (nanochat's own GPT.generate, row by row)
    new = generate(gpt, prompt_ids, 20, use_cache=True)   # the same through nanochat's Engine and its KVCache
    engine = load_engine()                 # nanochat.engine (KVCache, Engine) for your own cached forward steps
    save(gpt, "w.safetensors")

    python run_original.py --config cfg.json [--weights w.safetensors | --seed 0] [--fp32-rope] \
        --ids "5,9,17" [--generate 20] [--out lp.pt] [--save w.safetensors]

`cfg.json` holds GPTConfig's fields (sequence_len, vocab_size, n_layer, n_head, n_kv_head, n_embd); for a
released checkpoint they are `model_config` in its meta_<step>.json. The state dict uses nanochat's names:
    transformer.wte.weight                              token embedding
    transformer.h.<i>.attn.c_q|c_k|c_v|c_proj.weight    attention (no biases)
    transformer.h.<i>.mlp.c_fc|c_proj.weight            MLP (4 * n_embd, relu^2)
    lm_head.weight                                      untied output projection
The RMSNorms have no weights and the rotary tables (`cos`, `sin`) are non-persistent buffers.

Notes:
  - The model is nanochat's GPT, unchanged. GPT.forward takes no attention mask (no padding) and returns the
    soft-capped logits (15 * tanh(logits / 15)).
  - nanochat keeps its rotary tables in bfloat16 (`_precompute_rotary_embeddings`, and GPT.forward asserts it): a
    memory/speed choice for its bf16 GPU runs. In a float32 model that rounding is visible in the log-probs (about
    1e-3 on a tiny random model). `fp32_rope=True` (`--fp32-rope`) loads gpt.py with exactly two lines changed (the
    `.bfloat16()` cast of the tables and that assertion; see `load_gpt`) so the same tables stay float32: use it to
    compare with a float32 implementation at tight tolerance.
  - `build(..., seed=s)` uses nanochat's own `init_weights`, which zeroes lm_head and every c_proj: the logits are
    then all zero. `randomize(gpt, seed)` gives every weight a non-degenerate random value instead.
  - Generation: nanochat's GPT.generate (batch size 1, no KV cache: the whole sequence each step) with
    temperature=0, i.e. greedy argmax; `generate` runs it row by row. nanochat's KV cache lives in
    `nanochat/engine.py` (`KVCache`, passed as `GPT.forward(ids, kv_cache=cache)`, and `Engine.generate`, which
    prefills the prompt and then decodes one token at a time through it). engine.py imports
    `nanochat.checkpoint_manager`, which imports the tokenizer's packages (tokenizers, tiktoken and the repo's Rust
    `rustbpe` extension), not installed here and not needed by the model: `load_engine()` imports engine.py
    unchanged with a stand-in for that one module (its `load_model` only loads checkpoints from disk), and
    `generate(..., use_cache=True)` runs `Engine.generate` (temperature 0, one row at a time, no tool use).
"""

import argparse
import importlib
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NANOCHAT = os.path.join(os.path.dirname(HERE), "nanochat")  # the repo; the package is nanochat/nanochat/

_BF16_CAST = "cos, sin = cos.bfloat16(), sin.bfloat16() # keep them in bfloat16"
_BF16_ASSERT = 'assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"'


def load_gpt(fp32_rope=False):
    """nanochat.gpt as released, or (fp32_rope) the same source with the two bf16-table lines turned into no-ops."""
    if NANOCHAT not in sys.path:
        sys.path.insert(0, NANOCHAT)
    gpt = importlib.import_module("nanochat.gpt")
    if not fp32_rope:
        return gpt
    name = "nanochat.gpt_fp32_rope"
    if name in sys.modules:
        return sys.modules[name]
    src = open(gpt.__file__).read()
    for line in (_BF16_CAST, _BF16_ASSERT):
        assert src.count(line) == 1, f"expected once in gpt.py: {line}"
        src = src.replace(line, "pass  # fp32_rope (run_original.py): line removed")
    mod = types.ModuleType(name)
    mod.__file__ = gpt.__file__
    sys.modules[name] = mod
    exec(compile(src, gpt.__file__, "exec"), mod.__dict__)
    return mod


def build(config, seed=None, fp32_rope=False):
    """nanochat's GPT from a dict of GPTConfig fields, on CPU in float32, eval mode. With `seed`: nanochat's own
    init_weights (lm_head and c_proj zeroed). Otherwise torch's default init: load weights next."""
    gpt = load_gpt(fp32_rope)
    if seed is not None:
        torch.manual_seed(seed)
    model = gpt.GPT(gpt.GPTConfig(**config))
    if seed is not None:
        model.init_weights()
    return model.eval()  # float32 already on CPU; no .float(): it would also cast the bf16 rotary tables


def randomize(model, seed=0):
    """Every weight random (std 1/sqrt(fan_in) for matrices, 1 for the embedding): non-degenerate logits."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            v = torch.randn(p.shape, generator=g)
            p.copy_(v if name.endswith("wte.weight") else v / p.shape[-1] ** 0.5)
    return model


def load(model, weights):
    """Load a state dict (a dict, or a .safetensors / torch file) under nanochat's names, strictly."""
    if isinstance(weights, str):
        if weights.endswith(".safetensors"):
            from safetensors.torch import load_file

            weights = load_file(weights)
        else:
            weights = torch.load(weights, map_location="cpu")
    # nanochat's own checkpoints come from torch.compile'd models: strip its prefix, as checkpoint_manager does
    weights = {k.removeprefix("_orig_mod."): v.float() for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    return model


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


@torch.no_grad()
def logprobs(model, input_ids):
    """[batch, seq, vocab] float32 log-probabilities of GPT.forward's (soft-capped) logits."""
    return F.log_softmax(model(input_ids).float(), dim=-1)


def load_engine():
    """nanochat.engine, unchanged, without importing nanochat.checkpoint_manager (the tokenizer's packages)."""
    load_gpt()  # the repo on sys.path
    if "nanochat.engine" in sys.modules:
        return sys.modules["nanochat.engine"]
    stub = "nanochat.checkpoint_manager" not in sys.modules
    if stub:
        mod = types.ModuleType("nanochat.checkpoint_manager")

        def load_model(*args, **kwargs):
            raise RuntimeError("run_original.load_engine: checkpoint loading is not available; use build/load")

        mod.load_model = load_model
        sys.modules[mod.__name__] = mod
    try:
        return importlib.import_module("nanochat.engine")
    finally:
        if stub:
            del sys.modules["nanochat.checkpoint_manager"]


class _NoTools:
    """Engine needs a tokenizer only for its tool-use and stop tokens: none of them ever matches here."""

    def encode_special(self, s):
        return None

    def get_bos_token_id(self):
        return None


def generate(model, prompt_ids, max_new_tokens, use_cache=False):
    """[batch, max_new_tokens] greedy tokens (temperature 0), one row at a time: nanochat's GPT.generate (the whole
    sequence each step), or with use_cache=True nanochat's Engine.generate (prefill, then KVCache decoding)."""
    if use_cache:
        engine = load_engine().Engine(model, _NoTools())
        rows = [[col[0] for col, _ in engine.generate(row.tolist(), num_samples=1, max_tokens=max_new_tokens,
                                                      temperature=0.0)] for row in prompt_ids]
    else:
        rows = [list(model.generate(row.tolist(), max_new_tokens, temperature=0.0)) for row in prompt_ids]
    return torch.tensor(rows, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="JSON with GPTConfig's fields")
    p.add_argument("--weights", help="state dict under nanochat's names (.safetensors or torch file)")
    p.add_argument("--seed", type=int, default=0, help="without --weights: randomize() with this seed")
    p.add_argument("--fp32-rope", action="store_true")
    p.add_argument("--ids", required=True, help="comma-separated token ids (one row)")
    p.add_argument("--generate", type=int, default=0, help="also print this many greedy tokens")
    p.add_argument("--out", help="save the log-probs here (torch.save)")
    p.add_argument("--save", help="save the weights here (.safetensors)")
    a = p.parse_args()
    model = build(json.load(open(a.config)), fp32_rope=a.fp32_rope)
    load(model, a.weights) if a.weights else randomize(model, a.seed)
    if a.save:
        save(model, a.save)
    ids = torch.tensor([[int(x) for x in a.ids.split(",")]])
    lp = logprobs(model, ids)
    if a.out:
        torch.save(lp, a.out)
    print(tuple(lp.shape), "last position top-5:", lp[0, -1].topk(5))
    if a.generate:
        print("greedy:", generate(model, ids, a.generate)[0].tolist())


if __name__ == "__main__":
    main()
