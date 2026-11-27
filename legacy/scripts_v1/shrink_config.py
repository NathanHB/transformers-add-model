"""Shrink a checkpoint's config.json to a tiny model for scripts/equivalence.py.

  python3 scripts/shrink_config.py <model> ...   -> data/equivalence/<model>/tiny_config.json

Sizes go down (hidden 64, 4 heads, head_dim 16, 8 experts, vocab 512) while the structure stays: GQA stays
GQA, an MLA rank of None stays None, and the layers kept cover every distinct kind of layer in the per-layer
lists (layer_types, mlp_layer_types, sliding_windows, ...), in their original order. Model-specific keys
are handled by OVERRIDES. The result still has to be validated against the reference implementation
(it must build, run and keep the layer kinds), which equivalence_prep does.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_LAYERS = 4
DROP = {"quantization_config", "torch_dtype", "dtype", "transformers_version", "auto_map", "id2label", "label2id"}
SIZES = {
    "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32, "mlp_intermediate_size": 128,
    "head_dim": 16, "q_lora_rank": 32, "kv_lora_rank": 16, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
    "v_head_dim": 16, "rotary_dim": 8, "mamba_d_state": 16, "mamba_n_heads": 4, "mamba_d_head": 16,
    "mamba_d_ssm": 64, "mamba_chunk_size": 16, "mamba_n_groups": 1,
}
EXPERTS = ("n_routed_experts", "num_experts", "num_local_experts")
TOPK = ("num_experts_per_tok", "num_experts_per_token")
TOKEN_IDS = ("bos_token_id", "eos_token_id", "pad_token_id", "end_token_id")


def per_layer_keys(c):
    n = c["num_hidden_layers"]
    return [k for k, v in c.items() if isinstance(v, list) and len(v) == n]


def pick_layers(c):
    """Indices of N_LAYERS layers covering every distinct combination of the per-layer lists, first one kept."""
    keys = per_layer_keys(c)
    n = c["num_hidden_layers"]
    kind = [tuple(json.dumps(c[k][i]) for k in keys) for i in range(n)]
    picked = [0]
    for i in range(n):  # first occurrence of every kind
        if kind[i] not in {kind[j] for j in picked}:
            picked.append(i)
    for i in range(n):  # then fill up in order
        if len(picked) >= N_LAYERS:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked[:max(N_LAYERS, len(set(kind)))])


def shrink(c):
    c = {k: v for k, v in c.items() if k not in DROP}
    layers = pick_layers(c)
    for k in per_layer_keys(c):
        c[k] = [c[k][i] for i in layers]
    c["num_hidden_layers"] = len(layers)
    for k, v in SIZES.items():
        if c.get(k) is not None:
            c[k] = v
    heads, kv = c.get("num_attention_heads"), c.get("num_key_value_heads")
    if heads:
        c["num_attention_heads"] = 4
        if kv:
            c["num_key_value_heads"] = 4 if kv == heads else min(kv, 2)
    for k in EXPERTS:
        if c.get(k):
            c[k] = 8
    for k in TOPK:
        if c.get(k):
            c[k] = 2
    for k in ("n_shared_experts", "num_shared_experts"):
        if c.get(k):
            c[k] = min(c[k], 2)
    for k in ("first_k_dense_replace", "num_dense_layers"):
        if c.get(k):
            c[k] = 1
    for g, t in (("n_group", "topk_group"), ("num_expert_group", "topk_group")):
        if (c.get(g) or 1) > 1:
            c[g], c[t] = 4, 2
    if c.get("sliding_window"):
        c["sliding_window"] = 16
    if isinstance(c.get("sliding_windows"), list):
        c["sliding_windows"] = [16 if w else w for w in c["sliding_windows"]]
    if c.get("shared_intermediate_size"):
        c["shared_intermediate_size"] = 32
    vocab = 512
    c["vocab_size"] = vocab
    for k in TOKEN_IDS:
        v = c.get(k)
        if isinstance(v, int) and v >= vocab:
            c[k] = {"bos_token_id": 1, "end_token_id": 2, "eos_token_id": 2, "pad_token_id": 0}[k]
        elif isinstance(v, list):
            c[k] = [x if x < vocab else 2 for x in v]
    return c, layers


def kimi_linear(c, orig):
    # 1-indexed layer lists inside linear_attn_config.
    lac = dict(c["linear_attn_config"])
    n = c["num_hidden_layers"]
    lac.update(kda_layers=list(range(1, n)), full_attn_layers=[n], head_dim=16, num_heads=4)
    c["linear_attn_config"] = lac
    return c


OVERRIDES = {"kimi_linear": kimi_linear}


def main(models):
    for m in models:
        src = next(p for p in (f"{ROOT}/envs_paper/{m}/tests/checkpoint/config.json",
                               f"{ROOT}/envs/{m}/tests/checkpoint/config.json") if os.path.isfile(p))
        orig = json.load(open(src))
        c, layers = shrink(orig)
        if m in OVERRIDES:
            c = OVERRIDES[m](c, orig)
        out = f"{ROOT}/data/equivalence/{m}"
        os.makedirs(out, exist_ok=True)
        if os.path.isfile(f"{out}/tiny_config.json") and "--force" not in sys.argv:
            print(f"{m}: kept existing tiny_config.json")
            continue
        json.dump(c, open(f"{out}/tiny_config.json", "w"), indent=1)
        print(f"{m}: layers {layers} of {orig['num_hidden_layers']}")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
