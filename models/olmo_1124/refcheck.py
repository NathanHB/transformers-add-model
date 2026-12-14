"""Refcheck: AI2's OLMo code (olmo/model.py at the pinned commit, run by original_extra/run_original.py) vs the
reference transformers implementation (the merged PR), with the grader's own random weights, on the spec's tiny
config.

  <reference python> refcheck.py ref  <work dir>               # grade.py ref: reference weights, inputs, outputs
  <original python>  refcheck.py orig <app dir> <work dir>     # OLMo with those weights, compared

<app dir> holds `OLMo/` (the original) and `run_original.py` (original_extra), as /app/original/ in the image.
The reference's weights are mapped to OLMo's names as the PR's convert_olmo_1124_weights_to_hf.py maps them the
other way (q/k/v fused into att_proj; ff_proj = [up; gate], SwiGLU's `x, gate = chunk(2)`; attn_norm / ff_norm are
the post-attention / post-feedforward norms). The OLMo ModelConfig is the released OLMo 2 7B one
(configs/peteish7-weka.yaml) with the tiny config's sizes.
Pass: max |logprob diff| < 1e-4 on the full batch and on the left-padded batch (row 1's real positions), and the
same greedy tokens with and without OLMo's cache as the reference's.
"""

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = json.load(open(os.path.join(HERE, "..", "olmo_1124.json")))
TOL = 1e-4


def ref(work):
    sys.path.insert(0, os.path.join(ROOT, "task-template", "tests"))
    import grade

    os.makedirs(work, exist_ok=True)
    cfg = os.path.join(work, "tiny.json")
    json.dump(SPEC["tiny_config"], open(cfg, "w"), indent=1)
    grade.cmd_ref(cfg, os.path.join(work, "out"), "transformers")


def olmo_config(c):
    """The released OLMo 2 7B ModelConfig with the tiny config's sizes."""
    return dict(
        d_model=c["hidden_size"], n_heads=c["num_attention_heads"], n_kv_heads=c["num_key_value_heads"],
        n_layers=c["num_hidden_layers"], mlp_hidden_size=2 * c["intermediate_size"],
        rope_theta=c["rope_theta"], layer_norm_eps=c["rms_norm_eps"], max_sequence_length=c["max_position_embeddings"],
        vocab_size=c["vocab_size"], embedding_size=c["vocab_size"], weight_tying=c["tie_word_embeddings"],
        include_bias=c["attention_bias"], eos_token_id=0, pad_token_id=0,
    )


def to_olmo(sd, c):
    out = {"transformer.wte.weight": sd["model.embed_tokens.weight"],
           "transformer.ln_f.weight": sd["model.norm.weight"],
           "transformer.ff_out.weight": sd["lm_head.weight"]}
    for i in range(c["num_hidden_layers"]):
        p, b = f"model.layers.{i}.", f"transformer.blocks.{i}."
        a = p + "self_attn."
        out[b + "att_proj.weight"] = torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]])
        out[b + "attn_out.weight"] = sd[a + "o_proj.weight"]
        out[b + "q_norm.weight"] = sd[a + "q_norm.weight"]
        out[b + "k_norm.weight"] = sd[a + "k_norm.weight"]
        out[b + "ff_proj.weight"] = torch.cat([sd[p + "mlp.up_proj.weight"], sd[p + "mlp.gate_proj.weight"]])
        out[b + "ff_out.weight"] = sd[p + "mlp.down_proj.weight"]
        out[b + "attn_norm.weight"] = sd[p + "post_attention_layernorm.weight"]
        out[b + "ff_norm.weight"] = sd[p + "post_feedforward_layernorm.weight"]
    return out


def orig(app, work):
    sys.path.insert(0, app)
    import run_original as ro

    c = SPEC["tiny_config"]
    saved = torch.load(os.path.join(work, "out", "ref.pt"), weights_only=False)
    sd, x, exp = saved["state_dict"], saved["inputs"], saved["outputs"]
    cfg = ro.model_config(os.path.join(app, "OLMo", "configs", "peteish7-weka.yaml"), **olmo_config(c))
    model = ro.build(cfg)
    state = to_olmo(sd, c)
    missing, unexpected = model.load_state_dict(state, strict=False)
    n_ref = sum(t.numel() for k, t in sd.items() if not k.endswith("inv_freq"))
    n_orig = sum(t.numel() for t in model.state_dict().values())
    lp = lambda logits: torch.log_softmax(logits.float(), -1)
    full = (ro.logprobs(model, x["ids"]) - lp(exp["logits"])).abs()
    pad = (ro.logprobs(model, x["ids"], x["mask"]) - lp(exp["logits_padded"])).abs()
    targets = [exp["generated"], exp["generated_nocache"]]
    gen = ro.greedy(model, x["prompt"], targets[0].shape[1], use_cache=True)
    gen_nc = ro.greedy(model, x["prompt"], targets[0].shape[1], use_cache=False)
    report = {
        "missing": missing, "unexpected": unexpected, "values ref/orig": [n_ref, n_orig],
        "logprobs": full.max().item(), "padded row0": pad[0].max().item(), "padded row1 real": pad[1, 37:].max().item(),
        "gen": any(torch.equal(gen, t) for t in targets), "gen nocache": torch.equal(gen_nc, targets[1]),
    }
    ok = (not missing and not unexpected and n_ref == n_orig
          and max(report["logprobs"], report["padded row0"], report["padded row1 real"]) < TOL
          and report["gen"] and report["gen nocache"])
    print(json.dumps(report, indent=1))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        sys.exit(0 if orig(sys.argv[2], sys.argv[3]) else 1)
