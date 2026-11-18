"""Run DeepSeek-V4's own inference code (`../DeepSeek-V4-Flash/inference/model.py`) on CPU, unchanged.

Its kernels are GPU-only (tilelang), so this installs the CPU versions from cpu_kernels.py in their place,
then builds `model.Transformer` from a config in DeepSeek's format (the keys of `inference/config.json`).
Run it with /opt/original/venv/bin/python.

    from run_original import build, logprobs
    model = build("tiny_inference_config.json", seed=0)        # random weights, float32
    model = build(cfg, weights="w.safetensors")                 # or weights under DeepSeek's names
    lp = logprobs(model, input_ids)                             # [batch, seq, vocab] log-probabilities

    python run_original.py --config cfg.json --seed 0 --save w.safetensors --ids "1,2,3" --out lp.pt

Notes:
  - Weights are named as in the checkpoint (`layers.0.attn.wq_a.weight`, ...): `save` writes them, so the same
    weights can be loaded into another implementation.
  - DeepSeek's forward returns logits for the last position only; `logprobs` returns them for every position.
    It takes no attention mask (no padding): run padded rows one by one.
  - Keep `expert_dtype` null and `dtype` "bf16" in the config: the model is then cast to float32 (FP8/FP4
    weights are not supported here). Activation quantization is off by default, see cpu_kernels.py.
  - The model keeps its KV caches in the modules: every call with start_pos=0 starts a new sequence.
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
INFERENCE = os.path.join(os.path.dirname(HERE), "DeepSeek-V4-Flash", "inference")


def load_module():
    """DeepSeek's model.py with the CPU kernels in place of kernel.py and fast_hadamard_transform."""
    sys.path.insert(0, HERE)
    import cpu_kernels

    sys.modules["kernel"] = cpu_kernels
    sys.modules["fast_hadamard_transform"] = types.SimpleNamespace(hadamard_transform=cpu_kernels.hadamard_transform)
    sys.path.insert(0, INFERENCE)
    model = importlib.import_module("model")
    # rotate_activation asserts bfloat16 inputs (the GPU kernel's only dtype); the CPU transform takes any dtype.
    model.rotate_activation = lambda x: cpu_kernels.hadamard_transform(x, scale=x.size(-1) ** -0.5)
    return model


def build(config, weights=None, seed=None, dtype=torch.float32):
    """model.Transformer from a config (path or dict in inference/config.json format), on CPU in `dtype`."""
    m = load_module()
    cfg = json.load(open(config)) if isinstance(config, str) else dict(config)
    if cfg.get("expert_dtype") or cfg.get("dtype", "fp8") != "bf16":
        raise ValueError('use "dtype": "bf16" and "expert_dtype": null (FP8/FP4 weights are not supported on CPU)')
    args = m.ModelArgs(**cfg)
    torch.set_default_device("cpu")
    model = m.Transformer(args)
    # Cast the real floating-point tensors only: `model.to(dtype)` would also cast the complex rotary tables
    # (freqs_cis) to real, dropping their imaginary part.
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_floating_point():
            t.data = t.data.to(dtype)
    if weights is not None:
        from safetensors.torch import load_file

        missing, unexpected = model.load_state_dict(load_file(weights), strict=False)
        if missing or unexpected:
            raise ValueError(f"weights don't match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    elif seed is not None:
        randomize(model, args, seed)
    return model


def randomize(model, args, seed, std=0.05):
    """Random weights: normal(0, std), norms around 1, hash-routing tables with valid expert ids."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("tid2eid"):
                # distinct experts per token, as in the released table (DeepSeek's MoE.forward adds a
                # repeated expert only once)
                ranks = torch.rand(p.shape[0], args.n_routed_experts, generator=g).argsort(-1)
                p.copy_(ranks[:, : p.shape[1]].to(p.dtype))
            elif "norm" in name and name.endswith("weight"):
                p.copy_(1 + std * torch.randn(p.shape, generator=g))
            else:
                p.copy_(std * torch.randn(p.shape, generator=g))


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


@torch.inference_mode()
def logprobs(model, input_ids, start_pos=0):
    """Log-probabilities at every position (DeepSeek's forward, with the head applied to all positions)."""
    input_ids = torch.as_tensor(input_ids).long()
    h = model.embed(input_ids).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
    for layer in model.layers:
        h = layer(h, start_pos, input_ids)
    x = model.head.hc_head(h, model.hc_head_fn, model.hc_head_scale, model.hc_head_base)
    logits = F.linear(model.norm(x).float(), model.head.weight)
    return logits.log_softmax(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--weights")
    p.add_argument("--seed", type=int)
    p.add_argument("--save")
    p.add_argument("--ids", help="comma-separated token ids (one row)")
    p.add_argument("--out")
    a = p.parse_args()
    model = build(a.config, a.weights, a.seed)
    if a.save:
        save(model, a.save)
    if a.ids:
        lp = logprobs(model, [[int(t) for t in a.ids.split(",")]])
        if a.out:
            torch.save(lp, a.out)
        print("next-token argmax:", lp[0].argmax(-1).tolist())


if __name__ == "__main__":
    main()
