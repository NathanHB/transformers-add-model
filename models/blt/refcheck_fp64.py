"""Refcheck: Meta's BLT code (CPU support from original_extra/) vs the reference transformers implementation (merged
PR), same random weights, on the spec's tiny config.

  <original python> refcheck.py orig <original dir> <work dir>    # BLT args from the tiny config, random weights, log-probs
  <reference python> refcheck.py ref <work dir>                   # convert the weights as the PR's script does, compare

The original's weights are converted with the logic of the PR's convert_blt_weights_to_hf.py (key renames, the
entropy model under `patcher.`, the decoder's output as `lm_head`, hash embeddings fused into one table).
float64 variant (noise vs semantic): run under the strict-float64 shim. Rows run one at a time on both sides (BLT's patcher flattens a batch
into one sequence) and contain byte tokens only (ids 4..259: an EOS would start a new document in BLT's local
attention, which the reference doesn't model).
"""

import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "..", "blt.json")))
SEQ, ROWS, SEED = 96, 3, 0
WINDOW = 512  # BLT's local attention window (load_entropy_model's sliding_window); longer than SEQ


def multiple_of(*subs):
    """The FFN rounding `multiple_of` that gives every sub-config's intermediate_size (BLT's FeedForward rule)."""
    for m in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if all(s["intermediate_size"] == m * math.ceil(int(8 * s["hidden_size"] / 3) / m) for s in subs):
            return m
    raise ValueError("no multiple_of reproduces the intermediate sizes")


def blt_args(c):
    """The tiny config (transformers format) as BLT's ByteLatentTransformerArgs and LMTransformerArgs (entropy model):
    the inverse of the PR's merge_configurations, with the choices the released 1B/7B models use."""
    e, d, g, p = c["encoder_config"], c["decoder_config"], c["global_config"], c["patcher_config"]
    assert e["hidden_size"] == d["hidden_size"] and e["num_attention_heads"] == d["num_attention_heads"]
    args = {
        "vocab_size": c["vocab_size"], "dim": g["hidden_size"], "n_heads": g["num_attention_heads"],
        "dim_global": g["hidden_size"], "dim_local_encoder": e["hidden_size"], "dim_local_decoder": d["hidden_size"],
        "n_layers_global": g["num_hidden_layers"], "n_layers_local_encoder": e["num_hidden_layers"],
        "n_layers_local_decoder": d["num_hidden_layers"], "n_heads_global": g["num_attention_heads"],
        "n_heads_local_encoder": e["num_attention_heads"], "n_heads_local_decoder": d["num_attention_heads"],
        "n_kv_heads": e["num_key_value_heads"], "n_kv_heads_global": g["num_key_value_heads"],
        "patch_in_forward": True, "patch_size": c["patch_size"], "patching_mode": c["patching_mode"],
        "patching_threshold": c["patching_threshold"], "patching_threshold_add": c["patching_threshold_add"],
        "monotonicity": c["monotonicity"], "max_patch_length": c["max_patch_length"],
        "patching_batch_size": c["patching_batch_size"], "patching_device": "cpu",
        "max_seqlen": g["max_position_embeddings"], "max_encoder_seq_length": e["max_position_embeddings"],
        "use_local_encoder_transformer": True, "downsampling_by_pooling": "max",
        "cross_attn_encoder": True, "cross_attn_decoder": True, "cross_attn_k": c["cross_attn_k"],
        "cross_attn_nheads": e["num_attention_heads"], "cross_attn_init_by_pooling": True,
        "cross_attn_all_layers_encoder": e["cross_attn_all_layers"],
        "cross_attn_all_layers_decoder": d["cross_attn_all_layers"],
        "encoder_hash_byte_group_size": c["encoder_hash_byte_group_size"],
        "encoder_hash_byte_group_vocab": c["encoder_hash_byte_group_vocab"],
        "encoder_hash_byte_group_nb_functions": c["encoder_hash_byte_group_nb_functions"],
        "norm_eps": e["norm_eps"], "rope_theta": e["rope_theta"], "multiple_of": multiple_of(e, d, g),
        "ffn_dim_multiplier": 1.0, "dropout": 0.0, "local_attention_window_len": WINDOW,
        "attn_impl": "xformers", "attn_bias_type": "causal", "pm_size": c["pm_size"],
    }
    entropy = {
        "dim": p["hidden_size"], "n_layers": p["num_hidden_layers"], "n_heads": p["num_attention_heads"],
        "n_kv_heads": p["num_key_value_heads"], "vocab_size": p["vocab_size"],
        "max_seqlen": p["max_position_embeddings"], "norm_eps": p["norm_eps"], "rope_theta": p["rope_theta"],
        "multiple_of": multiple_of(p), "ffn_dim_multiplier": 1.0, "attn_impl": "xformers",
        "attn_bias_type": "local_block_causal", "sliding_window": WINDOW,
    }
    return args, entropy


def rows():
    g = torch.Generator().manual_seed(SEED)
    return torch.randint(4, 260, (ROWS, SEQ), generator=g)


def to_hf(state, config):
    """BLT state dict (entropy model under `patcher.`) -> the reference's names, as the PR's conversion script."""
    mapping = {".attention.": ".self_attn.", ".feed_forward.": ".mlp.", ".attention_norm.": ".input_layernorm.",
               ".ffn_norm.": ".post_attention_layernorm.", ".tok_embeddings.": ".embed_tokens.",
               ".cross_attn_norm_q.": ".q_norm.", ".cross_attn_norm_kv.": ".k_norm.", ".w1.": ".gate_proj.",
               ".w2.": ".down_proj.", ".w3.": ".up_proj.", ".wq.": ".q_proj.", ".wk.": ".k_proj.",
               ".wv.": ".v_proj.", ".wo.": ".o_proj.", ".output.": ".lm_head."}
    out = {}
    for k, v in state.items():
        if k.endswith("freqs_cis"):
            continue
        for a, b in mapping.items():
            k = k.replace(a, b)
        out[k] = v
    out["lm_head.weight"] = out.pop("local_decoder.lm_head.weight")
    out = {k if k == "lm_head.weight" or k.startswith("model.") else f"model.{k}": v for k, v in out.items()}
    hashes = sorted((k for k in out if "encoder_hash_tok_embedding." in k and k.split(".")[-2].isdigit()),
                    key=lambda k: int(k.split(".")[-2]))
    out["model.encoder_hash_tok_embedding.weight"] = torch.cat([out.pop(k) for k in hashes])
    return out


def orig(original_dir, work):
    sys.path.insert(0, os.path.join(original_dir, "cpu_support"))
    import run_original

    os.makedirs(work, exist_ok=True)
    args, entropy = blt_args(SPEC["tiny_config"])
    model = run_original.build(args, entropy, seed=SEED, dtype=torch.float64)
    run_original.save(model, os.path.join(work, "orig.safetensors"))
    ids = rows()
    lp = torch.cat([run_original.logprobs(model, ids[i:i + 1]) for i in range(ROWS)])
    torch.save({"ids": ids, "logprobs": lp}, os.path.join(work, "orig.pt"))
    print("orig", lp.shape)


def ref(work):
    from safetensors.torch import load_file

    from transformers import AutoConfig, BltForCausalLM

    config = AutoConfig.for_model("blt", **{k: v for k, v in SPEC["tiny_config"].items() if k != "model_type"})
    model = BltForCausalLM(config).double().eval()
    state = to_hf(load_file(os.path.join(work, "orig.safetensors")), SPEC["tiny_config"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "rotary_emb" not in m]
    print("missing", missing, "\nunexpected", unexpected)
    saved = torch.load(os.path.join(work, "orig.pt"))
    ids, want = saved["ids"], saved["logprobs"]
    with torch.no_grad():
        got = torch.cat([torch.log_softmax(model(input_ids=ids[i:i + 1]).logits.float(), -1) for i in range(ROWS)])
        batched = torch.log_softmax(model(input_ids=ids).logits.float(), -1)
    diffs = [(got[i] - want[i]).abs().max().item() for i in range(ROWS)]
    print("max |diff| per row:", diffs, "| reference batched vs one-by-one:", (batched - got).abs().max().item())
    ok = not missing and not unexpected and max(diffs) < 1e-4
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "orig":
        orig(sys.argv[2], sys.argv[3])
    else:
        sys.exit(0 if ref(sys.argv[2]) else 1)
