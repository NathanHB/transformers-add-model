"""Run Meta's BLT code (`../blt/bytelatent/`) on CPU, unchanged: the ByteLatentTransformer and its entropy model.

BLT's model code needs xformers (CUDA-only) and compiles flex attention, so this:
  - puts `cpu_support/xformers/` (a CPU version of the few xformers attention ops BLT uses, read its docstrings)
    first on the path;
  - sets BLT_ALLOW_MISSING_FLEX_ATTENTION=1 and runs flex attention (cross attention) and its block masks eagerly,
    without torch.compile.
Then it builds the model from BLT's own argument classes. Run it with /opt/original/venv/bin/python.

    from run_original import build, logprobs, save
    blt = build(args, entropy_args, seed=0)      # BLT's ByteLatentTransformerArgs / LMTransformerArgs (dicts)
    lp = logprobs(blt, input_ids)                # [batch, seq, vocab] log-probabilities, float32
    save(blt, "w.safetensors")                   # weights under BLT's names (entropy model under `patcher.`)

    python run_original.py --args a.json --entropy-args e.json --seed 0 --save w.safetensors --ids "70,71,72" --out lp.pt

Notes:
  - `build` gives the model a Patcher whose entropy model is the one built here (real-time entropy patching,
    as BLT does at inference with `patch_in_forward`); random weights come from BLT's own `init_weights`.
  - BLT's model drops `patching_threshold` / `patching_threshold_add` from its args (the Patcher's fields are
    named `threshold` / `threshold_add`) and uses the default 1.335442066192627, the released models' value;
    `build` sets them on the patcher from the args, so a config with another threshold patches as configured.
  - The Patcher runs the entropy model on the batch flattened into one sequence (BLT's `calculate_entropies`),
    so rows of a batch can influence each other's patching: patch one row at a time to compare row by row.
  - BLT's forward takes no attention mask (no padding). Byte tokens are ids 4..259 (0 BOE, 1 BOS, 2 EOS):
    an EOS inside a row starts a new document for the local models' attention.
"""

import argparse
import importlib
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
BLT = os.path.join(os.path.dirname(HERE), "blt")


def load_modules():
    """BLT's modules with the CPU xformers and eager flex attention in place."""
    os.environ.setdefault("BLT_ALLOW_MISSING_FLEX_ATTENTION", "1")
    sys.path.insert(0, HERE)  # cpu_support/xformers shadows the (absent) real one
    sys.path.insert(0, BLT)
    importlib.import_module("xformers")  # the CPU stand-in, before BLT's modules reference its ops
    from torch.nn.attention import flex_attention as fa

    base = importlib.import_module("bytelatent.base_transformer")
    latent = importlib.import_module("bytelatent.model.latent_transformer")
    blt = importlib.import_module("bytelatent.model.blt")
    transformer = importlib.import_module("bytelatent.transformer")
    patcher = importlib.import_module("bytelatent.data.patcher")
    # flex attention without torch.compile: PyTorch's eager implementation (same math, slow); block masks built
    # eagerly on CPU (create_block_mask defaults to device="cuda").
    base.flex_attention_comp = latent.flex_attention_comp = fa.flex_attention
    blt.create_block_mask = lambda *a, **k: fa.create_block_mask(*a, **{"device": "cpu", **k, "_compile": False})
    return blt, transformer, patcher


def build(args, entropy_args, seed=None, dtype=torch.float32):
    """ByteLatentTransformer from BLT's args (dicts of ByteLatentTransformerArgs / LMTransformerArgs fields) with a
    real-time entropy patcher, on CPU in `dtype`, in eval mode. With `seed`, weights from BLT's own init."""
    blt_mod, transformer, patcher_mod = load_modules()
    torch.set_default_dtype(dtype)
    if seed is not None:
        torch.manual_seed(seed)
    model = blt_mod.ByteLatentTransformer(blt_mod.ByteLatentTransformerArgs(**args))
    entropy_model = transformer.LMTransformer(transformer.LMTransformerArgs(**entropy_args))
    if seed is not None:
        model.init_weights()
        entropy_model.init_weights()
    # The Patcher pads/chunks the flattened batch to `entropy_model.max_length` (default 8192, the released entropy
    # model's max_seqlen); use the entropy model's own max_seqlen, so a tiny config runs on tiny chunks.
    entropy_model.max_length = entropy_args.get("max_seqlen", 8192)
    model.patcher.entropy_model = entropy_model.eval()
    model.patcher.device = "cpu"
    # ByteLatentTransformer builds its Patcher with PatcherArgs(patching_threshold=..., patching_threshold_add=...),
    # but PatcherArgs names those fields `threshold` / `threshold_add`, so they are dropped and the defaults used
    # (threshold 1.335442066192627, the released models' value). Apply the args' values, so others work too.
    if args.get("patching_threshold") is not None:
        model.patcher.threshold = args["patching_threshold"]
    model.patcher.threshold_add = args.get("patching_threshold_add")
    model.entropy_model = entropy_model  # registered, so the weights are saved/loaded with the model
    return model.eval()


@torch.no_grad()
def logprobs(model, input_ids):
    """[batch, seq, vocab] float32 log-probabilities of BLT's next-byte predictions (entropy patching on)."""
    return F.log_softmax(model(input_ids).float(), dim=-1)


def save(model, path):
    from safetensors.torch import save_file

    state = {}
    for k, v in model.state_dict().items():
        k = "patcher." + k[len("entropy_model."):] if k.startswith("entropy_model.") else k
        state[k] = v.contiguous()
    save_file(state, path)


def load(model, path):
    from safetensors.torch import load_file

    state = {("entropy_model." + k[len("patcher."):] if k.startswith("patcher.") else k): v
             for k, v in load_file(path).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.endswith("freqs_cis")]
    if missing or unexpected:
        raise ValueError(f"missing {missing} unexpected {unexpected}")
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--args", required=True)
    p.add_argument("--entropy-args", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights")
    p.add_argument("--save")
    p.add_argument("--ids", required=True, help="comma-separated byte token ids (one row)")
    p.add_argument("--out")
    a = p.parse_args()
    model = build(json.load(open(a.args)), json.load(open(a.entropy_args)), seed=None if a.weights else a.seed)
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
