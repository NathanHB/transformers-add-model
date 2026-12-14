"""Run CWM's own code (`../cwm/`: the model in `cwm/model/transformer.py`, its forward pass in
`cwm/fastgen/forward.py`) on CPU, unchanged.

CWM's `Transformer` module only holds the weights; the forward pass is fastgen's (`forward.prefill` /
`forward.decode`, packed sequences and a paged KV cache), which needs xformers (FlashAttention-3, RMSNorm) and
Triton kernels, all CUDA-only. So this:
  - puts `cpu_support/` first on the path: `xformers/` (CPU versions of the ops CWM uses) and `moodist.py` (an
    import-time stand-in, never called);
  - installs `cpu_kernels.py` (CPU versions of `cwm/fastgen/kernels/`: RoPE, paged copy) as `cwm.fastgen.kernels`.
Read their docstrings. Then it builds the model from CWM's own `TransformerArgs`. Run it with
/opt/original/venv/bin/python.

    from run_original import build, logprobs, generate, save, load
    model = build(args, seed=0)          # TransformerArgs fields (dict; `scaled_rope`, `window_attn` as dicts)
    lp = logprobs(model, input_ids)      # [batch, seq, vocab] float32 log-probabilities
    lp = logprobs(model, input_ids, attention_mask)   # padded rows: only positions with mask 1 are run
    out = generate(model, prompt_ids, max_new_tokens=20)              # greedy, prefill + paged-cache decoding
    out = generate(model, prompt_ids, max_new_tokens=20, use_cache=False)
    save(model, "w.safetensors"); load(model, "w.safetensors")      # weights under CWM's names

    python run_original.py --args a.json --seed 0 --save w.safetensors --ids "1,2,3" --out lp.pt

Notes:
  - Weights are named as in CWM's checkpoints (`tok_embeddings.weight`, `layers.0.attention.wq.weight`, ...).
    `build` without weights uses PyTorch's default initialization under `torch.manual_seed(seed)`.
  - `logprobs` calls `forward._forward` (what `forward.prefill` runs) with every position's logits kept;
    rows are packed as fastgen does, so a row's real tokens (mask 1, contiguous) start at position 0.
    Masked positions come back as 0.
  - fastgen keeps no state between calls here: each call allocates its own paged cache.
"""

import argparse
import importlib
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CWM = os.path.join(os.path.dirname(HERE), "cwm")  # the repository root (it contains the `cwm` package)
PAGE = 16  # rows per page of the paged KV cache


def load_modules():
    """CWM's transformer, fastgen forward and cache modules, with the CPU stand-ins in place."""
    for p in (CWM, HERE):  # HERE ends up first: its xformers/moodist shadow any installed ones
        if p not in sys.path:
            sys.path.insert(0, p)
    import cpu_kernels

    importlib.import_module("xformers")
    importlib.import_module("moodist")
    sys.modules["cwm.fastgen.kernels"] = cpu_kernels
    transformer = importlib.import_module("cwm.model.transformer")
    forward = importlib.import_module("cwm.fastgen.forward")
    cache = importlib.import_module("cwm.fastgen.utils.cache")
    return transformer, forward, cache


def make_args(args):
    """TransformerArgs from a dict of its fields (nested `scaled_rope` / `window_attn` dicts allowed)."""
    t, _, _ = load_modules()
    args = dict(args)
    if isinstance(args.get("scaled_rope"), dict):
        args["scaled_rope"] = t.ScaledRoPEArgs(**args["scaled_rope"])
    if isinstance(args.get("window_attn"), dict):
        args["window_attn"] = t.WindowAttentionArgs(**args["window_attn"])
    return t.TransformerArgs(**args)


def build(args, seed=None, weights=None, dtype=torch.float32):
    """CWM's Transformer from TransformerArgs (dict), on CPU in `dtype`, eval mode, ready for fastgen's forward."""
    t, fwd, _ = load_modules()
    if seed is not None:
        torch.manual_seed(seed)
    model = t.Transformer(make_args(args)).to(dtype)
    if weights is not None:
        load(model, weights)
    model.rope_freqs = fwd.rope_freqs(model)  # what fastgen's generator sets before running the model
    # fastgen's generator also calls forward.update_model, which only precomputes MLA weights (kv_lora_rank > 0,
    # not CWM) and asserts on CUDA stream capture, which a CPU-only torch can't answer: skip it for GQA models.
    if model.kv_lora_rank > 0:
        fwd.update_model(model, None)
    return model.eval()


def _paged(model, lengths):
    """A block table (one run of private pages per row) and a RawCache large enough for `lengths` tokens per row."""
    _, _, c = load_modules()
    pages = max(1, math.ceil(max(lengths) / PAGE))
    block_tbl = torch.arange(len(lengths) * pages, dtype=torch.int).view(len(lengths), pages)
    cache = c.RawCache.build(model, length=len(lengths) * pages * PAGE, dtype=model.output.weight.dtype)
    return block_tbl, cache


def _rows(input_ids, attention_mask):
    rows = []
    for i in range(input_ids.shape[0]):
        keep = torch.ones_like(input_ids[i], dtype=torch.bool) if attention_mask is None else attention_mask[i].bool()
        rows.append((keep, input_ids[i][keep]))
    return rows


@torch.no_grad()
def logprobs(model, input_ids, attention_mask=None):
    """[batch, seq, vocab] float32 log-probabilities from fastgen's prefill forward (rows packed)."""
    _, fwd, _ = load_modules()
    AttnBias = fwd.AttnBias
    rows = _rows(input_ids, attention_mask)
    lengths = [len(r) for _, r in rows]
    block_tbl, cache = _paged(model, lengths)
    bias = AttnBias.from_seqlens(q_seqlen=lengths, kv_seqlen=lengths, block_tables=block_tbl, page_size=PAGE)
    tokens = torch.cat([r for _, r in rows]).int()
    logits = fwd._forward(model, None, lengths, None, tokens, bias, None, cache, (0, 1), None, prefill=True)
    lp = F.log_softmax(logits.float(), dim=-1)
    out = torch.zeros(*input_ids.shape, lp.shape[-1])
    start = 0
    for i, (keep, r) in enumerate(rows):
        out[i, keep] = lp[start:start + len(r)]
        start += len(r)
    return out


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, use_cache=True):
    """Greedy continuation [batch, max_new_tokens] of equal-length prompts. With the cache: fastgen's
    `prefill` on the prompts, then `decode` one token at a time through a ModelState (as its generator does).
    Without: a full prefill forward over the whole sequence for every new token."""
    _, fwd, _ = load_modules()
    B, S = prompt_ids.shape
    if not use_cache:
        seq = prompt_ids
        for _ in range(max_new_tokens):
            nxt = logprobs(model, seq)[:, -1].argmax(-1)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
        return seq[:, S:]
    block_tbl, cache = _paged(model, [S + max_new_tokens] * B)
    logits, _ = fwd.prefill(model, None, prompt_ids.flatten().int(), [(0, S)] * B, block_tbl, PAGE, cache, (0, 1))
    nxt = logits.argmax(-1)
    out = [nxt]
    tokens = torch.zeros(B, dtype=torch.int)
    state = fwd.ModelState(B, tokens, block_tbl, PAGE, cache, (0, 1), torch.device("cpu"))
    for step in range(1, max_new_tokens):
        seqlen = torch.full((B,), S + step, dtype=torch.int)  # tokens in the cache once this one is added
        state.copy_inputs(block_tbl, nxt.int(), seqlen)
        nxt = fwd.decode(model, None, state).argmax(-1)
        out.append(nxt)
    return torch.stack(out, dim=1)


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


def load(model, path_or_state):
    from safetensors.torch import load_file

    state = load_file(path_or_state) if isinstance(path_or_state, str) else path_or_state
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"weights don't match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--args", required=True, help="TransformerArgs as JSON")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights")
    p.add_argument("--save")
    p.add_argument("--ids", required=True, help="comma-separated token ids (one row)")
    p.add_argument("--out")
    a = p.parse_args()
    model = build(json.load(open(a.args)), seed=a.seed, weights=a.weights)
    if a.save:
        save(model, a.save)
    lp = logprobs(model, torch.tensor([[int(x) for x in a.ids.split(",")]]))
    if a.out:
        torch.save(lp, a.out)
    print(lp.shape, lp[0, -1].topk(5))


if __name__ == "__main__":
    main()
