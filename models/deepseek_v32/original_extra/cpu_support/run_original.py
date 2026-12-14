"""Run DeepSeek-V3.2-Exp's own inference code (`../DeepSeek-V3.2-Exp/inference/model.py`) on CPU, unchanged.

Its kernels are GPU-only (tilelang), so this installs the CPU versions from cpu_kernels.py in their place, then
builds `model.Transformer` from a config in DeepSeek's format (`ModelArgs`, the keys of
`inference/config_671B_v3.2.json`). Run it with /opt/original/venv/bin/python.

    from run_original import build, logprobs, generate
    model = build("tiny_inference_config.json", seed=0)      # random weights, float32
    model = build(cfg, weights="w.safetensors")               # or weights under DeepSeek's names
    lp = logprobs(model, input_ids)                           # [batch, seq, vocab] log-probabilities
    out = generate(model, prompt_ids, 20)                     # greedy, with the KV cache (decode path)

    python run_original.py --config cfg.json --seed 0 --save w.safetensors --ids "1,2,3" --out lp.pt

What the runner sets up around model.py (nothing in DeepSeek's files is edited):
  - kernel.py and fast_hadamard_transform are replaced by cpu_kernels.py (see its docstring: activation
    quantization is off by default, so the indexer's key cache is kept in float32 instead of FP8).
  - A single-process gloo process group: `Indexer.forward` calls `dist.broadcast` unconditionally.
  - `model.block_size` (the FP8 quantization block, 128) is set to `index_head_dim` when that is smaller than
    128, so small test configs work: act_quant needs the quantized dims (`kv_lora_rank`, `index_head_dim`)
    to be multiples of it. Without quantization it has no numerical effect.
  - `Gate` builds its routing bias (the checkpoint's `e_score_correction_bias`) only when `dim == 7168`, the
    released model's size. The runner adds it to every gate of smaller configs, so they route like the
    released model (bias added to the scores for the expert and group choice, not to the weights).
  - `Transformer.forward` returns the last position's logits only; `logprobs` returns every position's.
    The model takes no attention mask (no padding): run padded rows one by one, without their padding.
  - Keep `dtype` "bf16" (the model is then cast to float32; FP8 weights are not supported here).
  - The model keeps its KV caches in the modules: every call with start_pos=0 starts a new sequence.

Weights are named as in DeepSeek's converted checkpoint (`inference/convert.py`: `layers.0.attn.wq_a.weight`,
`layers.1.ffn.experts.0.w1.weight`, `layers.1.ffn.gate.bias`, ...).
"""

import argparse
import importlib
import json
import os
import sys
import tempfile
import types

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
INFERENCE = os.path.join(os.path.dirname(HERE), "DeepSeek-V3.2-Exp", "inference")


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
    if not dist.is_initialized():
        store = os.path.join(tempfile.mkdtemp(), "store")
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=0, world_size=1)
    return model, cpu_kernels


def build(config, weights=None, seed=None, dtype=torch.float32):
    """model.Transformer from a config (path or dict in ModelArgs format), on CPU in `dtype`."""
    m, kernels = load_module()
    cfg = json.load(open(config)) if isinstance(config, str) else dict(config)
    if cfg.get("dtype", "bf16") != "bf16":
        raise ValueError('use "dtype": "bf16" (FP8 weights are not supported on CPU)')
    args = m.ModelArgs(**cfg)
    m.block_size = min(128, args.index_head_dim)
    if args.kv_lora_rank % m.block_size:
        raise ValueError(f"kv_lora_rank must be a multiple of {m.block_size} (the quantization block)")
    torch.set_default_device("cpu")
    model = m.Transformer(args)
    for module in model.modules():
        if isinstance(module, m.Gate) and module.bias is None:
            module.bias = nn.Parameter(torch.zeros(args.n_routed_experts, dtype=torch.float32))
        if isinstance(module, m.Indexer) and not kernels.SIMULATE_ACTIVATION_QUANT:
            module.k_cache = torch.zeros(module.k_cache.shape, dtype=torch.float32)
    # Cast the real floating-point tensors only: `model.to(dtype)` would also cast the complex rotary table
    # (freqs_cis) to real, dropping its imaginary part.
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_floating_point():
            t.data = t.data.to(dtype)
    if weights is not None:
        sd = weights
        if isinstance(weights, str):
            from safetensors.torch import load_file

            sd = load_file(weights)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"weights don't match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    elif seed is not None:
        randomize(model, seed)
    return model


def randomize(model, seed, std=0.05):
    """Random weights: normal(0, std), norms around 1."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + std * torch.randn(p.shape, generator=g))
            else:
                p.copy_(std * torch.randn(p.shape, generator=g))


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


@torch.inference_mode()
def forward(model, tokens, start_pos=0):
    """Logits at every position: `Transformer.forward` with the head applied to all positions, not the last."""
    tokens = torch.as_tensor(tokens).long()
    seqlen = tokens.size(1)
    freqs_cis = model.freqs_cis[start_pos : start_pos + seqlen]
    mask = torch.full((seqlen, seqlen), float("-inf")).triu_(1) if seqlen > 1 else None
    h, residual = model.embed(tokens), None
    for layer in model.layers:
        h, residual = layer(h, residual, start_pos, freqs_cis, mask)
    h, _ = model.norm(h, residual)
    return model.head(h.float())


def logprobs(model, input_ids, start_pos=0):
    return forward(model, input_ids, start_pos).log_softmax(-1)


@torch.inference_mode()
def generate(model, prompt, max_new_tokens, use_cache=True):
    """Greedy generation (as `generate.py` with temperature 0). use_cache: prefill once, then one token per
    step at start_pos (the model's decode branch); otherwise rerun the whole sequence every step."""
    tokens = torch.as_tensor(prompt).long()
    n = tokens.size(1)
    logits = model(tokens, 0) if use_cache else None
    for i in range(max_new_tokens):
        if use_cache:
            if i:
                logits = model(tokens[:, -1:], n + i - 1)
        else:
            logits = model(tokens, 0)
        tokens = torch.cat([tokens, logits.argmax(-1, keepdim=True)], dim=1)
    return tokens[:, n:]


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
