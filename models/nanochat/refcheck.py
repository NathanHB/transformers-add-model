"""Refcheck: karpathy/nanochat's own GPT (nanochat/gpt.py, via original_extra/runner/run_original.py) vs the reference
transformers implementation (the merged PR), under the grader's own random weights, on the spec's tiny config.

  PYTHONPATH=<merge tree>/src <reference python> refcheck.py ref <work dir>        # grade.py ref -> <work>/out/ref.pt
  <original python> refcheck.py orig <original dir> <work dir>                    # nanochat's GPT on those weights, compare

`ref` is exactly the grader's reference step (task-template/tests/grade.py ref): the merged NanoChatForCausalLM with every
weight seeded-random, its inputs and outputs. `orig` builds nanochat's GPT from its own GPTConfig (the tiny config's
values), loads those weights renamed to nanochat's names (as the PR's convert_nanochat_checkpoints.py maps them, in
reverse) and compares with what the grader recorded:
  - log-probs on the full batch;
  - the left-padded batch: row 0 in full, and row 1's real positions (nanochat's forward takes no mask, so it runs on
    the real tokens alone; RoPE + QK-norm make attention depend on relative positions only);
  - greedy generation, without nanochat's KV cache (GPT.generate) and with it (Engine.generate, KVCache), temperature
    0, vs the reference's uncached and cached generations.
Pass: max |logprob diff| < 1e-4 and equal generations, with the rotary tables in float32 (`fp32_rope`, see the
runner: nanochat stores them in bfloat16, a GPU memory choice). The released-as-is (bf16 tables) difference is
printed too, for information. The tiny config's rms_norm_eps is float32's machine epsilon (1.1920928955078125e-07):
nanochat's norm is F.rms_norm without eps, i.e. that value in float32 (the converted config.json says 1e-6, which
alone moves the tiny model's log-probs by ~1e-4).
"""

import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = json.load(open(os.path.join(HERE, "..", "nanochat.json")))
TOL = 1e-4
PAD = 37  # grade/equivalence.inputs: row 1 left-padded by 37


def gpt_config(c):
    """The tiny config (transformers format) as nanochat's GPTConfig fields; checks what nanochat hard-codes."""
    assert c["intermediate_size"] == 4 * c["hidden_size"] and c["hidden_act"] == "relu2"
    assert c["rope_parameters"]["rope_theta"] == 10000.0 and c.get("final_logit_softcapping", 15.0) == 15.0
    assert not c["tie_word_embeddings"] and not c["attention_bias"]
    return {"sequence_len": c["max_position_embeddings"], "vocab_size": c["vocab_size"],
            "n_layer": c["num_hidden_layers"], "n_head": c["num_attention_heads"],
            "n_kv_head": c["num_key_value_heads"], "n_embd": c["hidden_size"]}


def to_nanochat(sd):
    """Reference (transformers) names -> nanochat's."""
    names = {"self_attn.q_proj": "attn.c_q", "self_attn.k_proj": "attn.c_k", "self_attn.v_proj": "attn.c_v",
             "self_attn.o_proj": "attn.c_proj", "mlp.fc1": "mlp.c_fc", "mlp.fc2": "mlp.c_proj"}
    out = {}
    for k, v in sd.items():
        if k == "model.embed_tokens.weight":
            out["transformer.wte.weight"] = v
        elif k == "lm_head.weight":
            out[k] = v
        else:
            i, rest = k.removeprefix("model.layers.").split(".", 1)
            mod = rest.removesuffix(".weight")
            out[f"transformer.h.{i}.{names[mod]}.weight"] = v
    return out


def ref(work):
    tiny = os.path.join(work, "tiny.json")
    os.makedirs(work, exist_ok=True)
    json.dump(SPEC["tiny_config"], open(tiny, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "task-template", "tests", "grade.py"), "ref", tiny,
                    os.path.join(work, "out")], check=True, cwd="/tmp")


def lp(logits):
    return torch.log_softmax(logits.double(), dim=-1)


def orig(original_dir, work):
    # the task's layout: /app/original/{nanochat (the repo), runner (original_extra)}
    app = os.path.join(work, "original")
    os.makedirs(app, exist_ok=True)
    for name, target in (("nanochat", os.path.abspath(original_dir)),
                         ("runner", os.path.join(HERE, "original_extra", "runner"))):
        link = os.path.join(app, name)
        if not os.path.islink(link):
            os.symlink(target, link)
    sys.path.insert(0, os.path.join(app, "runner"))
    import run_original

    saved = torch.load(os.path.join(work, "out", "ref.pt"), weights_only=False)
    sd, x, exp = to_nanochat(saved["state_dict"]), saved["inputs"], saved["outputs"]
    cfg = gpt_config(SPEC["tiny_config"])
    ok = True
    for fp32_rope in (True, False):
        model = run_original.load(run_original.build(cfg, fp32_rope=fp32_rope), sd)
        with torch.no_grad():
            full = (lp(model(x["ids"])) - lp(exp["logits"])).abs().max().item()
            row0 = (lp(model(x["ids"][:1])) - lp(exp["logits_padded"][:1])).abs().max().item()
            row1 = (lp(model(x["ids"][1:, PAD:])) - lp(exp["logits_padded"][1:, PAD:])).abs().max().item()
        n = exp["generated"].shape[1]
        gen = run_original.generate(model, x["prompt"], n)
        gen_kv = run_original.generate(model, x["prompt"], n, use_cache=True)
        gen_eq = (torch.equal(gen_kv, exp["generated"]), torch.equal(gen, exp["generated_nocache"]))
        tag = "fp32 rope tables" if fp32_rope else "as released (bf16 rope tables)"
        print(f"{tag}: max |logprob diff| full {full:.2e} | padded row0 {row0:.2e} row1 real {row1:.2e} "
              f"| greedy == reference (KVCache vs cache, no cache vs no cache) {gen_eq}")
        if fp32_rope:
            ok = max(full, row0, row1) < TOL and all(gen_eq)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        sys.exit(0 if orig(sys.argv[2], sys.argv[3]) else 1)
