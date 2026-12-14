"""Refcheck: NX-AI's xLSTM-large code (mlstm_kernels' native backends, via original_extra/cpu_support/run_original.py)
vs the reference transformers implementation (merged PR + reference_fix.patch), with the grader's own random weights.

  PYTHONPATH=<merge>/src <reference python> task-template/tests/grade.py ref <tiny.json> <out>   # the grader's weights + outputs
  <original python> models/xlstm/refcheck.py <original root> <out>                      # load them by name, compare

<original root> holds `xlstm/` (the repo) and `cpu_support/` (original_extra), as /app/original does in the task.
The grader's state dict maps onto xLSTMLarge by renaming (backbone.embeddings -> embedding, mlstm_layer.query/key/
value -> q/k/v); everything else has the same name. Compared as the grader does: log-probs of the full batch, the
padded batch (row 0, and row 1's real positions: neither side applies a mask), greedy generation with the
recurrent state and without (re-running the prefix). Pass: max |logprob diff| < 1e-4 and equal generations.
"""

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "..", "xlstm.json")))
TOL = 1e-4
RENAMES = {"backbone.embeddings.": "embedding.", ".mlstm_layer.query.": ".mlstm_layer.q.",
           ".mlstm_layer.key.": ".mlstm_layer.k.", ".mlstm_layer.value.": ".mlstm_layer.v."}


def large_config(c):
    """The tiny config (transformers format) as xLSTMLargeConfig fields."""
    keys = ["vocab_size", "num_heads", "use_bias", "norm_eps", "norm_reduction_force_float32", "add_out_norm",
            "qk_dim_factor", "v_dim_factor", "chunk_size", "autocast_kernel_dtype", "eps", "inference_state_dtype",
            "ffn_proj_factor", "ffn_round_up_to_multiple_of", "gate_soft_cap", "output_logit_soft_cap",
            "weight_mode"]
    return {"embedding_dim": c["hidden_size"], "num_blocks": c["num_hidden_layers"], **{k: c[k] for k in keys}}


def to_original(sd):
    out = {}
    for k, v in sd.items():
        for a, b in RENAMES.items():
            k = k.replace(a, b)
        out[k] = v
    return out


def main(root, out_dir):
    sys.path.insert(0, os.path.join(root, "cpu_support"))
    import run_original

    ref = torch.load(os.path.join(out_dir, "ref.pt"), weights_only=False)
    x, exp = ref["inputs"], ref["outputs"]
    model = run_original.build(large_config(SPEC["tiny_config"]), seed=0)
    missing, unexpected = model.load_state_dict(to_original(ref["state_dict"]), strict=False)
    print("missing", missing, "| unexpected", unexpected)

    def d(a, b, rows=slice(None), cols=slice(None)):
        a = torch.log_softmax(a.double(), -1)[rows, cols]
        b = torch.log_softmax(b.double(), -1)[rows, cols]
        return (a - b).abs().max().item()

    with torch.no_grad():
        logits, _ = model(x["ids"])
    r = {"logprobs": d(logits, exp["logits"]),
         "padded_row0": d(logits, exp["logits_padded"], rows=0),
         "padded_row1_real": d(logits, exp["logits_padded"], rows=1, cols=slice(37, None))}
    n = exp["generated"].shape[1]
    gen = run_original.generate(model, x["prompt"], n)
    gen_nocache = run_original.generate(model, x["prompt"], n, use_state=False)
    r["generation_equal"] = bool(torch.equal(gen, exp["generated"]))
    r["generation_equal_without_cache"] = bool(torch.equal(gen_nocache, exp["generated_nocache"]))
    r["ok"] = (not missing and not unexpected and max(r["logprobs"], r["padded_row0"], r["padded_row1_real"]) < TOL
               and r["generation_equal"] and r["generation_equal_without_cache"])
    print(json.dumps(r, indent=1))
    print("PASS" if r["ok"] else "FAIL")
    return r["ok"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1], sys.argv[2]) else 1)
