"""Refcheck: DeepSeek-V3.2-Exp's own inference code (inference/model.py, on CPU via original_extra/) vs the reference
transformers implementation (merged PR), with the grader's own random weights, on the spec's tiny config.

  PYTHONPATH=<merged tree>/src <reference python> refcheck.py ref <work dir>     # grade.py ref: weights, inputs, outputs
  <original python> refcheck.py orig <original dir> <work dir> [--break X]     # DeepSeek's code on the same weights

<original dir> holds `DeepSeek-V3.2-Exp/` (the Hub snapshot) and `cpu_support/` (models/deepseek_v32/original_extra/
cpu_support), as /app/original/ does in the task image.

The reference's weights are mapped to DeepSeek's names as `inference/convert.py` maps the released checkpoint
(fused experts split back per expert, gate half first). Compared like the grader: log-probs of the full batch, of
the left-padded batch (row 0, and row 1's real positions: the original takes no mask, so row 1 runs without its
padding; RoPE is relative, so the position offset doesn't matter), and greedy generations with the KV cache
(DeepSeek's decode branch) and without. Pass: max |logprob diff| < 1e-4 and equal generations.

--break (negative tests, must FAIL): `topk` sets index_topk to 4096 in the original (dense attention), `swap`
swaps each expert's gate and up projections, `nobias` drops the routing bias.
"""

import json
import os
import re
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SPEC = json.load(open(os.path.join(HERE, "..", "deepseek_v32.json")))
TOL = 1e-4


def model_args(c):
    """The tiny config (transformers format) as DeepSeek's ModelArgs."""
    rs = c["rope_scaling"]
    return {
        "max_batch_size": 4, "max_seq_len": c["max_position_embeddings"], "dtype": "bf16", "scale_fmt": None,
        "vocab_size": c["vocab_size"], "dim": c["hidden_size"], "inter_dim": c["intermediate_size"],
        "moe_inter_dim": c["moe_intermediate_size"], "n_layers": c["num_hidden_layers"],
        "n_dense_layers": c["first_k_dense_replace"], "n_heads": c["num_attention_heads"],
        "n_routed_experts": c["n_routed_experts"], "n_shared_experts": c["n_shared_experts"],
        "n_activated_experts": c["num_experts_per_tok"], "n_expert_groups": c["n_group"],
        "n_limited_groups": c["topk_group"], "score_func": c["scoring_func"], "route_scale": c["routed_scaling_factor"],
        "q_lora_rank": c["q_lora_rank"], "kv_lora_rank": c["kv_lora_rank"], "qk_nope_head_dim": c["qk_nope_head_dim"],
        "qk_rope_head_dim": c["qk_rope_head_dim"], "v_head_dim": c["v_head_dim"],
        "original_seq_len": rs["original_max_position_embeddings"], "rope_theta": c["rope_theta"],
        "rope_factor": rs["factor"], "beta_fast": rs["beta_fast"], "beta_slow": rs["beta_slow"],
        "mscale": rs["mscale_all_dim"], "index_n_heads": c["index_n_heads"], "index_head_dim": c["index_head_dim"],
        "index_topk": c["index_topk"],
    }


RENAME = {"self_attn": "attn", "mlp": "ffn", "e_score_correction_bias": "bias", "embed_tokens": "embed",
          "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "q_a_proj": "wq_a",
          "q_a_layernorm": "q_norm", "q_b_proj": "wq_b", "kv_a_proj_with_mqa": "wkv_a", "kv_a_layernorm": "kv_norm",
          "kv_b_proj": "wkv_b", "o_proj": "wo", "gate_proj": "w1", "down_proj": "w2", "up_proj": "w3",
          "lm_head": "head"}


def to_deepseek(sd, swap=False):
    out = {}
    for k, v in sd.items():
        if "rotary_emb" in k:
            continue
        name = k.removeprefix("model.")
        if m := re.match(r"(layers\.\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", name):
            for e in range(v.shape[0]):
                pre = f"{m.group(1)}.ffn.experts.{e}"
                if m.group(2) == "gate_up_proj":
                    gate, up = v[e].chunk(2, dim=0)
                    if swap:
                        gate, up = up, gate
                    out[f"{pre}.w1.weight"], out[f"{pre}.w3.weight"] = gate.contiguous(), up.contiguous()
                else:
                    out[f"{pre}.w2.weight"] = v[e].contiguous()
            continue
        name = ".".join(RENAME.get(p, p) for p in name.split("."))
        out[name] = v.float().contiguous()
    return out


def ref(work):
    os.makedirs(work, exist_ok=True)
    tiny = os.path.join(work, "tiny.json")
    json.dump(SPEC["tiny_config"], open(tiny, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "task-template", "tests", "grade.py"), "ref", tiny,
                    os.path.join(work, "out")], check=True)


def orig(original_dir, work, brk=None):
    sys.path.insert(0, os.path.join(original_dir, "cpu_support"))
    import run_original

    c = SPEC["tiny_config"]
    saved = torch.load(os.path.join(work, "out", "ref.pt"), weights_only=False)
    x, exp = saved["inputs"], saved["outputs"]
    args = model_args(c)
    if brk == "topk":
        args["index_topk"] = 4096
    sd = to_deepseek(saved["state_dict"], swap=brk == "swap")
    if brk == "nobias":
        sd = {k: torch.zeros_like(v) if k.endswith("gate.bias") else v for k, v in sd.items()}
    model = run_original.build(args, weights=sd)

    def diff(got, want, rows=slice(None), cols=slice(None)):
        want = torch.log_softmax(want.double(), -1)
        return (got.double()[rows, cols] - want[rows, cols]).abs().max().item()

    lp = run_original.logprobs(model, x["ids"])
    real = x["mask"][1].bool()
    lp1 = run_original.logprobs(model, x["ids"][1:2, real])[0]
    report = {
        "full": diff(lp, exp["logits"]),
        "padded_row0": diff(lp[0], exp["logits_padded"][0]),
        "padded_row1_real": diff(lp1, exp["logits_padded"][1, real]),
        "argmax_agreement": (lp.argmax(-1) == exp["logits"].argmax(-1)).double().mean().item(),
    }
    n = exp["generated"].shape[1]
    refs = (exp["generated"], exp["generated_nocache"])
    report["reference_cache_consistent"] = bool(torch.equal(*refs))
    report["gen_cache"] = any(torch.equal(run_original.generate(model, x["prompt"], n), r) for r in refs)
    report["gen_nocache"] = any(torch.equal(run_original.generate(model, x["prompt"], n, use_cache=False), r)
                                for r in refs)
    ok = max(report["full"], report["padded_row0"], report["padded_row1_real"]) < TOL and report["gen_cache"] \
        and report["gen_nocache"]
    print(report)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2])
    else:
        brk = sys.argv[sys.argv.index("--break") + 1] if "--break" in sys.argv else None
        sys.exit(0 if orig(sys.argv[2], sys.argv[3], brk) else 1)
