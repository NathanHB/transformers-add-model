"""Run AI2's OLMo model code (`OLMo/olmo/model.py`, configured by `OLMo/olmo/config.py`) on CPU, unchanged.

OLMo is a whole training codebase; only its model is needed here. This puts `OLMo/` on the path, builds
`olmo.model.OLMo` from an `olmo.config.ModelConfig` (the `model:` section of an OLMo training YAML, or a dict of
ModelConfig fields), and runs OLMo's own forward pass, with and without its key/value cache. Run it with
/opt/original/venv/bin/python (torch plus the few packages `import olmo` needs; no transformers).

    from run_original import build, model_config, logprobs, greedy, save, load
    cfg = model_config("OLMo/configs/peteish7-weka.yaml")   # the OLMo 2 7B (November 2024) architecture
    cfg = model_config({**cfg_dict, "d_model": 64, ...})     # or ModelConfig fields as a dict (overrides allowed)
    model = build(cfg, seed=0)                             # OLMo's own init (`reset_parameters`), eval mode, CPU
    lp = logprobs(model, input_ids, attention_mask=None)   # [batch, seq, vocab] float32 log-probabilities
    ids = greedy(model, prompt, 20, use_cache=True)        # greedy continuation via OLMo's past_key_values
    save(model, "w.safetensors"); load(model, "w.safetensors")   # weights under OLMo's own names

    python run_original.py --config OLMo/configs/peteish7-weka.yaml --set d_model=64 n_layers=2 n_heads=4 \
        mlp_hidden_size=256 vocab_size=512 embedding_size=512 --seed 0 --ids 1,2,3 [--weights w.safetensors] [--save w.safetensors]

Notes:
  - `build` forces `flash_attention=False` and `init_device="cpu"` (the released configs set flash attention and
    meta init for GPU training; the model falls back to torch's scaled_dot_product_attention), and turns off
    dropout by putting the model in eval mode. Everything else is the given ModelConfig.
  - OLMo 2 (the "peteish" configs) is `block_type: sequential` with `norm_after: true` and
    `attention_layer_norm: true`: read `OLMoSequentialBlock.forward` and `OLMoBlock.attention` in model.py.
  - The vocabulary the model outputs is `embedding_size` (padded), not `vocab_size`.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OLMO = os.path.join(HERE, "OLMo")
if OLMO not in sys.path:
    sys.path.insert(0, OLMO)

from olmo.config import ModelConfig  # noqa: E402
from olmo.model import OLMo  # noqa: E402


def model_config(source, **overrides):
    """An olmo.config.ModelConfig from an OLMo training YAML (its `model:` section), a dict of ModelConfig fields,
    or a ModelConfig, with `overrides` (ModelConfig fields) applied."""
    if isinstance(source, ModelConfig):
        from dataclasses import asdict

        source = asdict(source)
    if isinstance(source, (str, os.PathLike)):
        from omegaconf import OmegaConf

        source = OmegaConf.to_container(OmegaConf.load(source)["model"], resolve=False)
    fields = {**dict(source), **overrides, "flash_attention": False, "init_device": "cpu"}
    return ModelConfig.new(**fields)


def build(config, seed=None, dtype=torch.float32):
    """olmo.model.OLMo from a ModelConfig (or anything `model_config` takes), on CPU in `dtype`, in eval mode.
    With `seed`, weights from OLMo's own initialization (`reset_parameters`)."""
    if not isinstance(config, ModelConfig) or config.flash_attention or config.init_device != "cpu":
        config = model_config(config)
    if seed is not None:
        torch.manual_seed(seed)
    model = OLMo(config, init_params=True)
    return model.to(dtype).eval()


@torch.no_grad()
def logprobs(model, input_ids, attention_mask=None):
    """[batch, seq, vocab] float32 log-probabilities (attention_mask: 1 = real token, 0 = padding, as in HF)."""
    return F.log_softmax(model(input_ids, attention_mask=attention_mask).logits.float(), dim=-1)


@torch.no_grad()
def greedy(model, prompt, new_tokens, use_cache=True):
    """[batch, new_tokens] greedy continuation of `prompt` (no padding), with OLMo's key/value cache
    (`past_key_values` / `attn_key_values`) or recomputing the whole sequence each step."""
    ids, past, out = prompt, None, []
    step = prompt
    for _ in range(new_tokens):
        if use_cache:
            o = model(step, past_key_values=past, use_cache=True)
            past = o.attn_key_values
        else:
            o = model(ids)
        nxt = o.logits[:, -1].float().argmax(-1, keepdim=True)
        out.append(nxt)
        ids = torch.cat([ids, nxt], dim=1)
        step = nxt
    return torch.cat(out, dim=1)


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


def load(model, path):
    from safetensors.torch import load_file

    missing, unexpected = model.load_state_dict(load_file(path), strict=False)
    if missing or unexpected:
        raise ValueError(f"missing {missing} unexpected {unexpected}")
    return model


def _value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="an OLMo training YAML (its model: section) or a JSON of ModelConfig fields")
    p.add_argument("--set", nargs="*", default=[], help="ModelConfig overrides, field=value")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights")
    p.add_argument("--save")
    p.add_argument("--ids", required=True, help="comma-separated token ids (one row)")
    p.add_argument("--out")
    a = p.parse_args()
    src = json.load(open(a.config)) if a.config.endswith(".json") else a.config
    cfg = model_config(src, **{k: _value(v) for k, v in (s.split("=", 1) for s in a.set)})
    model = build(cfg, seed=None if a.weights else a.seed)
    if a.weights:
        load(model, a.weights)
    if a.save:
        save(model, a.save)
    lp = logprobs(model, torch.tensor([[int(x) for x in a.ids.split(",")]]))
    if a.out:
        torch.save(lp, a.out)
    print(lp.shape, lp[0, -1].topk(5))


if __name__ == "__main__":
    main()
