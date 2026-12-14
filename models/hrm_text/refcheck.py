"""Refcheck: sapientinc/HRM-Text's own model (models/baselines/hrm_nocarry_bp_warmup.py + models/lm_head.py, via
original_extra/cpu_support/run_original.py) vs the reference transformers implementation (the merged PR), under the
grader's own random weights, on the spec's tiny config.

  PYTHONPATH=<merge tree>/src <reference python> refcheck.py ref <work dir>     # grade.py ref -> <work>/out/ref.pt
  <original python> refcheck.py orig <original dir> <work dir> [--mutate X]     # HRM-Text on those weights, compare

`ref` is exactly the grader's reference step (task-template/tests/grade.py ref). `orig` builds HRM-Text's model from its own
config fields (the tiny config translated), loads the grader's weights renamed and fused the way the PR's
conversion_mapping.py splits the released checkpoint (gqkv_proj = [gate; q; k; v], gate_up_proj = [gate; up]), and
compares with what the grader recorded:
  - log-probs on the full batch (HRM-Text's packed varlen PrefixLM path with an empty prefix = causal LM);
  - the left-padded batch: row 0 in full and row 1's real positions (HRM-Text packs the real tokens only);
  - greedy generation with HRM-Text's static KV cache (attn_type "causal": the released prefixlm prefill makes the
    whole prompt bidirectional, which the grader's plain input_ids don't ask for) and without a cache, vs the
    reference's cached and uncached generations.
Pass: max |logprob diff| < 1e-4 and equal generations, with zL_init kept in float32 (`fp32_zl_init`; HRM-Text
hard-codes a bfloat16 buffer). The as-released (bf16 zL_init) difference is printed for information.
`--mutate` is the negative test: one fewer L cycle / H cycle in the original, or q and k swapped in the fusion.
"""

import json
import math
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = json.load(open(os.path.join(HERE, "..", "hrm_text.json")))
TOL = 1e-4
PAD = 37  # grade/equivalence.inputs: row 1 left-padded by 37


def hrm_config(c, mutate=None):
    """The tiny config (transformers format) as HRM-Text's config fields; checks what HRM-Text hard-codes."""
    h, n = c["hidden_size"], c["num_attention_heads"]
    expansion = c["intermediate_size"] * 3 / (2 * h)
    assert -(round(expansion * h * 2 / 3) // -256) * 256 == c["intermediate_size"]
    assert c["head_dim"] == h // n and c["num_key_value_heads"] == n
    assert math.isclose(c["embedding_scale"], math.sqrt(h)), "lecun_normal: embedding scale = 1 / in_std = sqrt(hidden)"
    assert not c["tie_word_embeddings"] and not c.get("attention_bias") and not c.get("mlp_bias")
    assert c.get("hidden_act", "silu") == "silu"
    cfg = {"vocab_size": c["vocab_size"], "hidden_size": h, "num_heads": n, "n_layers": 2 * c["num_hidden_layers"],
           "half_layers": True, "expansion": expansion, "H_cycles": c["H_cycles"], "L_cycles": c["L_cycles"],
           "max_seq_len": c["max_position_embeddings"], "rope_theta": c["rope_theta"], "norm_eps": c["rms_norm_eps"]}
    if mutate == "L_cycles":
        cfg["L_cycles"] -= 1
    if mutate == "H_cycles":
        cfg["H_cycles"] -= 1
    return cfg


def to_hrm(sd, mutate=None):
    """Reference (transformers) names -> HRM-Text's, fusing what HRM-Text keeps fused."""
    out = {"embed_tokens.embedding_weight": sd["model.embed_tokens.weight"], "lm_head.weight": sd["lm_head.weight"],
           "model.zL_init": sd["model.z_L_init"]}
    used = {"model.embed_tokens.weight", "lm_head.weight", "model.z_L_init"}
    for stack, level in (("H_module", "H_level"), ("L_module", "L_level")):
        i = 0
        while f"model.{stack}.layers.{i}.self_attn.q_proj.weight" in sd:
            r, o = f"model.{stack}.layers.{i}.", f"model.{level}.core.layers.{i}."
            parts = ["gate_proj", "q_proj", "k_proj", "v_proj"]
            if mutate == "swap_qk":
                parts = ["gate_proj", "k_proj", "q_proj", "v_proj"]
            out[o + "attn.gqkv_proj.weight"] = torch.cat([sd[r + f"self_attn.{p}.weight"] for p in parts])
            out[o + "attn.o_proj.weight"] = sd[r + "self_attn.o_proj.weight"]
            out[o + "mlp.gate_up_proj.weight"] = torch.cat([sd[r + "mlp.gate_proj.weight"], sd[r + "mlp.up_proj.weight"]])
            out[o + "mlp.down_proj.weight"] = sd[r + "mlp.down_proj.weight"]
            used |= {r + f"self_attn.{p}.weight" for p in ("gate_proj", "q_proj", "k_proj", "v_proj", "o_proj")}
            used |= {r + f"mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")}
            i += 1
    unused = sorted(k for k, v in sd.items() if k not in used and v.is_floating_point())
    assert not unused, f"reference tensors with no HRM-Text counterpart: {unused}"
    return out


def ref(work):
    tiny = os.path.join(work, "tiny.json")
    os.makedirs(work, exist_ok=True)
    json.dump(SPEC["tiny_config"], open(tiny, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "task-template", "tests", "grade.py"), "ref", tiny,
                    os.path.join(work, "out")], check=True, cwd="/tmp")


def lp(logits):
    return torch.log_softmax(logits.double(), dim=-1)


def orig(original_dir, work, mutate=None):
    # the task's layout: /app/original/{HRM-Text (the repo), cpu_support (original_extra)}
    app = os.path.join(work, "original")
    os.makedirs(app, exist_ok=True)
    for name, target in (("HRM-Text", os.path.abspath(original_dir)),
                         ("cpu_support", os.path.join(HERE, "original_extra", "cpu_support"))):
        link = os.path.join(app, name)
        if not os.path.islink(link):
            os.symlink(target, link)
    sys.path.insert(0, os.path.join(app, "cpu_support"))
    import run_original

    saved = torch.load(os.path.join(work, "out", "ref.pt"), weights_only=False)
    sd, x, exp = to_hrm(saved["state_dict"], mutate), saved["inputs"], saved["outputs"]
    cfg = hrm_config(SPEC["tiny_config"], mutate)
    print("reference tensors:", len(saved["state_dict"]), "-> HRM-Text tensors:", len(sd))
    ok = True
    for fp32 in (True, False):
        model = run_original.load(run_original.build(cfg, fp32_zl_init=fp32), sd)
        full = (run_original.logprobs(model, x["ids"]).double() - lp(exp["logits"])).abs().max().item()
        pad = run_original.logprobs(model, x["ids"], x["mask"]).double()
        row0 = (pad[:1] - lp(exp["logits_padded"][:1])).abs().max().item()
        row1 = (pad[1:, PAD:] - lp(exp["logits_padded"][1:, PAD:])).abs().max().item()
        causal = run_original.load(run_original.build(cfg, fp32_zl_init=fp32, attn_type="causal"), sd)
        n = exp["generated"].shape[1]
        gen = run_original.generate(causal, x["prompt"], n)
        gen_nc = run_original.generate(model, x["prompt"], n, use_cache=False)
        gen_eq = (torch.equal(gen, exp["generated"]), torch.equal(gen, exp["generated_nocache"]),
                  torch.equal(gen_nc, exp["generated_nocache"]))
        tag = "zL_init float32" if fp32 else "as released (bf16 zL_init)"
        print(f"{tag}: max |logprob diff| full {full:.2e} | padded row0 {row0:.2e} row1 real {row1:.2e} "
              f"| greedy == reference (HRM cache vs ref cache, HRM cache vs ref no-cache, HRM no-cache vs ref "
              f"no-cache) {gen_eq}")
        if fp32:
            ok = max(full, row0, row1) < TOL and all(gen_eq)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        mut = sys.argv[sys.argv.index("--mutate") + 1] if "--mutate" in sys.argv else None
        sys.exit(0 if orig(sys.argv[2], sys.argv[3], mut) else 1)
