"""Refcheck: CWM's own code (cwm/model/transformer.py + fastgen's forward, on CPU via original_extra/) vs the reference
transformers implementation (merged PR), with the grader's own random weights, on the spec's tiny config.

  PYTHONPATH=<merged tree>/src <reference python> refcheck.py ref <work dir>     # grade.py ref: weights, inputs, outputs
  <original python> refcheck.py orig <original dir> <work dir>                  # CWM on the same weights, compare

<original dir> holds `cwm/` (the repository) and `cpu_support/` (models/cwm/original_extra/cpu_support), as
/app/original/ does in the task image.

The reference's weights are mapped to CWM's names as the released checkpoint's conversion must have done (the PR
ships no conversion script): Llama-style key renames, and q/k projections un-permuted from transformers'
rotate-half RoPE layout back to CWM's interleaved-pair layout. Compared, like the grader: log-probs of the full
batch, of the left-padded batch (row 0, and row 1's real positions), and greedy generations with and without the
cache. Pass: max |logprob diff| < 1e-4 and equal generations.
"""

import json
import math
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = json.load(open(os.path.join(HERE, "..", "cwm.json")))
TOL = 1e-4


def cwm_args(c):
    """The tiny config (transformers format) as CWM's TransformerArgs: the inverse of the conversion."""
    n = c["num_hidden_layers"]
    full = {i for i, t in enumerate(c["layer_types"]) if t == "full_attention"}
    window = None
    for last in (True, False):
        for k in range(1, n + 1):
            if {i for i in range(n) if i % k == 0 or (last and i == n - 1)} == full:
                window = {"window_pattern": k, "global_last_layer": last, "local_window": c["sliding_window"],
                          "global_window": None}
                break
        if window:
            break
    assert window, f"layer_types {c['layer_types']} isn't a CWM window pattern"
    hidden = int(2 * 4 * c["hidden_size"] / 3)  # FeedForward(hidden_dim=ffn_exp * dim) with ffn_exp 4
    ffn = None
    for mult in (1.3125, c["intermediate_size"] / hidden):  # 1.3125: the released model's (16384 -> 21504)
        for m in (1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
            if m * math.ceil(int(mult * hidden) / m) == c["intermediate_size"]:
                ffn = {"ffn_dim_multiplier": mult, "multiple_of": m}
                break
        if ffn:
            break
    assert ffn, "no ffn_dim_multiplier/multiple_of reproduces intermediate_size"
    rs = c.get("rope_scaling") or {}
    args = {
        "dim": c["hidden_size"], "n_layers": n, "n_heads": c["num_attention_heads"],
        "n_kv_heads": c["num_key_value_heads"], "head_dim": c["head_dim"], "vocab_size": c["vocab_size"],
        "norm_eps": c["rms_norm_eps"], "rope_theta": c["rope_theta"], "max_seq_len": c["max_position_embeddings"],
        "window_attn": window, **ffn,
    }
    if rs.get("rope_type") == "llama3":
        args["pos_embed_impl"] = "scaled_rope"
        args["scaled_rope"] = {"scale_factor": int(rs["factor"]), "old_context_len": rs["original_max_position_embeddings"],
                               "low_freq_factor": int(rs["low_freq_factor"]), "high_freq_factor": int(rs["high_freq_factor"])}
    return args


def unpermute(w, n_heads):
    """transformers' rotate-half q/k layout -> CWM's interleaved pairs (inverse of Llama's conversion permute)."""
    out_dim, dim = w.shape
    return w.view(n_heads, 2, out_dim // n_heads // 2, dim).transpose(1, 2).reshape(out_dim, dim)


def to_cwm(sd, c):
    rename = {"model.embed_tokens.": "tok_embeddings.", "model.norm.": "norm.", "lm_head.": "output.",
              "model.layers.": "layers.", ".self_attn.q_proj.": ".attention.wq.", ".self_attn.k_proj.": ".attention.wk.",
              ".self_attn.v_proj.": ".attention.wv.", ".self_attn.o_proj.": ".attention.wo.",
              ".mlp.gate_proj.": ".feed_forward.w1.", ".mlp.up_proj.": ".feed_forward.w3.",
              ".mlp.down_proj.": ".feed_forward.w2.", ".input_layernorm.": ".attention_norm.",
              ".post_attention_layernorm.": ".ffn_norm."}
    out = {}
    for k, v in sd.items():
        if "rotary_emb" in k:
            continue
        name = k
        for a, b in rename.items():
            name = name.replace(a, b)
        if name.endswith("attention.wq.weight"):
            v = unpermute(v, c["num_attention_heads"])
        elif name.endswith("attention.wk.weight"):
            v = unpermute(v, c["num_key_value_heads"])
        out[name] = v.float().contiguous()
    return out


def ref(work):
    os.makedirs(work, exist_ok=True)
    tiny = os.path.join(work, "tiny.json")
    json.dump(SPEC["tiny_config"], open(tiny, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "task-template", "tests", "grade.py"), "ref", tiny,
                    os.path.join(work, "out")], check=True)


def orig(original_dir, work):
    sys.path.insert(0, os.path.join(original_dir, "cpu_support"))
    import run_original

    c = SPEC["tiny_config"]
    saved = torch.load(os.path.join(work, "out", "ref.pt"), weights_only=False)
    x, exp = saved["inputs"], saved["outputs"]
    model = run_original.build(cwm_args(c))
    run_original.load(model, to_cwm(saved["state_dict"], c))

    def diff(got, want, rows=slice(None), cols=slice(None)):
        want = torch.log_softmax(want.float(), -1)
        return (got[rows, cols] - want[rows, cols]).abs().max().item()

    lp = run_original.logprobs(model, x["ids"])
    lpp = run_original.logprobs(model, x["ids"], x["mask"])
    real = x["mask"][1].bool()
    report = {
        "full": diff(lp, exp["logits"]),
        "padded_row0": diff(lpp, exp["logits_padded"], rows=0),
        "padded_row1_real": diff(lpp, exp["logits_padded"], rows=1, cols=real),
    }
    gen = run_original.generate(model, x["prompt"], exp["generated"].shape[1])
    gen_nc = run_original.generate(model, x["prompt"], exp["generated"].shape[1], use_cache=False)
    refs = (exp["generated"], exp["generated_nocache"])
    report["gen_cache"] = any(torch.equal(gen, r) for r in refs)
    report["gen_nocache"] = any(torch.equal(gen_nc, r) for r in refs)
    ok = max(report["full"], report["padded_row0"], report["padded_row1_real"]) < TOL and report["gen_cache"] \
        and report["gen_nocache"]
    print(report)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        sys.exit(0 if orig(sys.argv[2], sys.argv[3]) else 1)
