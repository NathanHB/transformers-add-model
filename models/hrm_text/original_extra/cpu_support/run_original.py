"""Run HRM-Text's own model (`../HRM-Text`: models/baselines/hrm_nocarry_bp_warmup.py with models/lm_head.py) on CPU,
float32, from a small config: build it from HRM-Text's own classes, load a state dict, and get log-probabilities and
greedy generations. Run it with /opt/original/venv/bin/python.

    from run_original import build, load, logprobs, generate
    model = build({"vocab_size": 512, "hidden_size": 64, "num_heads": 4, "n_layers": 4, "expansion": 6, ...})
    load(model, sd)                              # a dict or a .safetensors file; HRM-Text's names (below), strict
    lp = logprobs(model, input_ids, mask)        # [batch, seq, vocab] float32 log-probabilities (packed varlen path)
    new = generate(model, prompt_ids, 20)        # [batch, 20] greedy tokens, with HRM-Text's static KV cache

    python run_original.py --config cfg.json [--weights w.safetensors | --seed 0] --ids "5,9,17" [--generate 20]

The config holds HRM-Text's own fields (what `config/arch/net/hrm.yaml` + `config/arch/size/*.yaml` give, plus the
tokenizer's vocab_size); `DEFAULTS` below fills the ones the released run left at their yaml values. For the
released checkpoint (size XL): hidden_size 1536, num_heads 12, n_layers 32 with half_layers (16 per H / L stack),
expansion 4 (-> intermediate 4096), H_cycles 2, L_cycles 3, max_seq_len 4096, rope_theta 10000, vocab 65536.

State dict names (HRM-Text's own, as `model.state_dict()` gives them; no biases, the RMSNorms have no weights):
    embed_tokens.embedding_weight                            token embedding (scaled by 1/in_std = sqrt(hidden))
    lm_head.weight                                           output projection (untied)
    model.zL_init                                            initial L state [hidden]
    model.{H,L}_level.core.layers.<i>.attn.gqkv_proj.weight  fused [gate; q; k; v] projections, heads-major
    model.{H,L}_level.core.layers.<i>.attn.o_proj.weight
    model.{H,L}_level.core.layers.<i>.mlp.gate_up_proj.weight  fused [gate; up]
    model.{H,L}_level.core.layers.<i>.mlp.down_proj.weight
The rotary tables are non-persistent buffers.

How the model runs (all HRM-Text's code, unchanged; this file only builds the inputs):
  - `logprobs` takes the training path: rows packed into one varlen sequence (padding dropped; positions restart at
    0 per row), `compute_aux_seq_tensors_scalars` for cu_seqlens, and HRM-Text's PrefixLM FlashAttention
    (`flash_attn_varlen_prefixlm`): the first `prefix_lens[b]` tokens of row b attend bidirectionally, the rest
    causally. `prefix_lens=None` means no prefix, i.e. a plain causal LM.
  - `generate` follows simple_inference_engine.py (`_prefill`, `_batched_decode`, without torch.compile): one static
    cache per (H cycle) and per (L iteration), filled by `flash_attn_with_kvcache`, greedy argmax. Note that the
    prefill attends with `causal = (attn_type == "causal")`: with the released `attn_type: prefixlm` the whole prompt
    is one bidirectional prefix. `build(..., attn_type="causal")` gives a causal prompt instead.
  - FlashAttention-3 is CUDA-only: `flash_attn_interface.py` next to this file is a plain-PyTorch CPU stand-in for
    the two entry points HRM-Text uses (see its docstring).
  - `zL_init` is a bfloat16 buffer in HRM-Text (`nn.Buffer(..., dtype=torch.bfloat16)`, "hardcoded dtype"): loading
    float32 weights rounds it to bfloat16. `fp32_zl_init=True` keeps that one buffer in float32 (same values, no
    rounding) so a float32 implementation can be compared at tight tolerance.
  - eval mode, `torch.no_grad()`: HRM-Text's one-step-gradient / bp_steps logic only changes what gets gradients.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
HRM = os.path.join(os.path.dirname(HERE), "HRM-Text")  # the repo, as /app/original/HRM-Text

DEFAULTS = {  # config/arch/net/hrm.yaml and config/arch/size/XL.yaml values that aren't sizes
    "half_layers": True, "H_override": {}, "attn_type": "prefixlm", "init_type": "lecun_normal", "norm_type": "pre",
    "norm_eps": 1e-6, "pos_emb_type": "rope", "rope_theta": 10000.0, "max_seq_len": 4096,
}


def _import():
    for p in (HERE, HRM):
        if p not in sys.path:
            sys.path.insert(0, p)
    import flash_attn_interface  # noqa: F401  (the CPU stand-in; registers torch.ops.flash_attn_3.fwd)
    from models.baselines.hrm_nocarry_bp_warmup import HierarchicalReasoningModel
    from models.flash_attention_prefixlm_v2 import compute_aux_seq_tensors_scalars
    from models.lm_head import LMHead

    return HierarchicalReasoningModel, LMHead, compute_aux_seq_tensors_scalars


def build(config, seed=0, fp32_zl_init=False, **overrides):
    """HRM-Text's LMHead(HierarchicalReasoningModel) from a dict of its config fields, CPU float32, eval mode."""
    HierarchicalReasoningModel, LMHead, _ = _import()
    cfg = DEFAULTS | dict(config) | overrides
    torch.manual_seed(seed)
    model = LMHead(HierarchicalReasoningModel(cfg), cfg)
    if fp32_zl_init:
        model.model.zL_init = torch.nn.Buffer(model.model.zL_init.float(), persistent=True)
    return model.eval()


def load(model, weights):
    """Load a state dict (a dict or a .safetensors file) under HRM-Text's names, strictly."""
    if isinstance(weights, str):
        from safetensors.torch import load_file

        weights = load_file(weights)
    model.load_state_dict(weights, strict=True)
    return model


def _varlen_batch(input_ids, mask, prefix_lens):
    _, _, compute_aux_seq_tensors_scalars = _import()
    rows = [ids[m.bool()] for ids, m in zip(input_ids, mask)]
    lens = np.array([len(r) for r in rows], dtype=np.int32)
    prefix = np.zeros_like(lens) if prefix_lens is None else np.asarray(prefix_lens, dtype=np.int32)
    total = int(lens.sum())
    tensors, scalars = compute_aux_seq_tensors_scalars(prefix, lens - prefix, total + 1)
    batch = {"inputs": torch.cat(rows), "position_ids": torch.cat([torch.arange(n) for n in lens])}
    batch |= {k: torch.from_numpy(v) for k, v in tensors.items()}
    batch |= {k: torch.tensor(v) for k, v in scalars.items()}  # CPU scalar tensors, as pretrain.py passes them
    return batch, lens


@torch.no_grad()
def logprobs(model, input_ids, mask=None, prefix_lens=None):
    """[batch, seq, vocab] float32 log-probs; positions where mask == 0 are left 0. prefix_lens: per-row prefix."""
    mask = torch.ones_like(input_ids) if mask is None else mask
    batch, lens = _varlen_batch(input_ids, mask, prefix_lens)
    _, logits = model(carry=None, batch=batch)
    lp = F.log_softmax(logits.float(), dim=-1)
    out = torch.zeros(*input_ids.shape, lp.shape[-1])
    out[mask.bool()] = lp[: int(lens.sum())]
    return out


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, use_cache=True):
    """[batch, max_new_tokens] greedy tokens. use_cache: HRM-Text's static KV cache (simple_inference_engine's
    prefill + batched decode); otherwise the whole sequence is re-run through `logprobs` at every step."""
    B, L = prompt_ids.shape
    if not use_cache:
        seq = prompt_ids.clone()
        for _ in range(max_new_tokens):
            seq = torch.cat([seq, logprobs(model, seq)[:, -1].argmax(-1, keepdim=True)], dim=1)
        return seq[:, L:]
    cache = model.create_cache(max_batch_size=B, max_seq_len=L + max_new_tokens, dtype=torch.float32, device="cpu")
    # _prefill: one row at a time on its cache slice, like the engine
    last = torch.empty(B, dtype=torch.long)
    for i in range(B):
        sl = {k: [[c._replace(keys=c.keys[i:i + 1], values=c.values[i:i + 1]) for c in layer] for layer in v]
              for k, v in cache.items()}
        _, logits = model(carry=None, batch={"inputs": prompt_ids[i].unsqueeze(0), "position_ids": torch.arange(L),
                                             "cache": sl, "cache_lengths": 0})
        last[i] = logits[..., -1, :].argmax(-1)[0]
    lengths = torch.full((B,), L, dtype=torch.int32)
    out = [last]
    for _ in range(max_new_tokens - 1):  # _batched_decode
        _, logits = model(carry=None, batch={"inputs": last.unsqueeze(-1), "position_ids": lengths.unsqueeze(-1),
                                             "cache": cache, "cache_lengths": lengths})
        last = logits[..., -1, :].argmax(-1)
        lengths = lengths + 1
        out.append(last)
    return torch.stack(out, dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="JSON with HRM-Text's config fields (see DEFAULTS)")
    p.add_argument("--weights", help=".safetensors under HRM-Text's names")
    p.add_argument("--seed", type=int, default=0, help="without --weights: HRM-Text's own init with this seed")
    p.add_argument("--fp32-zl-init", action="store_true")
    p.add_argument("--attn-type", choices=["prefixlm", "causal"])
    p.add_argument("--prefix-len", type=int, default=0)
    p.add_argument("--ids", required=True, help="comma-separated token ids (one row)")
    p.add_argument("--generate", type=int, default=0)
    p.add_argument("--out", help="save the log-probs here (torch.save)")
    a = p.parse_args()
    extra = {"attn_type": a.attn_type} if a.attn_type else {}
    model = build(json.load(open(a.config)), seed=a.seed, fp32_zl_init=a.fp32_zl_init, **extra)
    if a.weights:
        load(model, a.weights)
    ids = torch.tensor([[int(x) for x in a.ids.split(",")]])
    lp = logprobs(model, ids, prefix_lens=[a.prefix_len])
    if a.out:
        torch.save(lp, a.out)
    print(tuple(lp.shape), "last position top-5:", lp[0, -1].topk(5))
    if a.generate:
        print("greedy:", generate(model, ids, a.generate)[0].tolist())


if __name__ == "__main__":
    main()
