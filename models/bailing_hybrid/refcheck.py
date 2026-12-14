"""Refgrade for bailing_hybrid with an explicit weight mapping: grade.py's own `check` (same ref.pt, same inputs,
same metrics and report), but the reference's random weights reach the remote code through a fixed name table
instead of equivalence.Matching's search.

Why: the remote code names the MLA output projection `attention.dense` and the KDA one `attention.o_proj`, while
the reference calls both `self_attn.o_proj`. Matching decides per name pattern (layer index removed), so one
reference pattern can't feed two remote-code patterns, and with every KDA projection of the same shape the search
can't recover (MLA layers stay unfilled). The table below is the PR's own checkpoint conversion
(`conversion_mapping.py`, `bailing_hybrid`: word_embeddings -> embed_tokens, attention -> self_attn,
dense -> o_proj, f_proj/dt_bias/A_log -> forget_gate.*, q/k/v_conv1d concatenated (dim 0) -> conv1d,
expert_bias -> e_score_correction_bias), applied in reverse. Every reference tensor must be used and every
remote-code tensor filled, else it raises.

  PYTHONPATH=<cpu_support> <orig python> refcheck.py <grade dir> <original dir> [--released-padding]

<grade dir> holds tiny.json and out/ref.pt from `grade.py ref` (refgrade.sh). Writes <grade dir>/report.json.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(HERE, "original_extra", "cpu_support"), os.path.join(ROOT, "task-template", "tests")]

import torch  # noqa: E402

import equivalence  # noqa: E402

RULES = [  # reference name -> remote-code name, applied in order
    (r"^model\.embed_tokens\.", "model.word_embeddings."),
    (r"\.self_attn\.forget_gate\.f_proj\.", ".self_attn.f_proj."),
    (r"\.self_attn\.forget_gate\.(dt_bias|A_log)$", r".self_attn.\1"),
    (r"\.self_attn\.", ".attention."),
    (r"\.mlp\.gate\.e_score_correction_bias$", ".mlp.gate.expert_bias"),
    (r"\.experts\.(\d+)\.down_proj$", r".experts.\1.down_proj.weight"),  # adapt_experts' per-expert name
]


class ExplicitMatching:
    points = []

    def __init__(self, ref_sd, agent_sd):
        self.ref_sd, self.agent_sd = ref_sd, agent_sd

    def state_dict(self, choice=None):
        out, used = {}, set()
        for name, t in self.ref_sd.items():
            target = name
            for pat, rep in RULES:
                target = re.sub(pat, rep, target)
            if target.endswith(".attention.o_proj.weight"):
                dense = target.replace(".o_proj.", ".dense.")
                if dense in self.agent_sd:  # MLA layer: the remote code's `dense`
                    target = dense
            if target.endswith(".attention.conv1d.weight"):  # q, k, v convs concatenated
                parts = [target.replace(".conv1d.", f".{p}_conv1d.") for p in "qkv"]
                if all(p in self.agent_sd for p in parts):
                    sizes = [self.agent_sd[p].shape[0] for p in parts]
                    for p, piece in zip(parts, torch.split(t, sizes, dim=0)):
                        assert piece.shape == self.agent_sd[p].shape, (p, piece.shape)
                        out[p] = piece.clone()
                    used.add(name)
                continue
            if target in self.agent_sd:
                src = t
                if src.shape != self.agent_sd[target].shape and src.dim() == 2 and \
                        src.T.shape == self.agent_sd[target].shape:  # per-expert slices transposed
                    src = src.T.contiguous()
                assert src.shape == self.agent_sd[target].shape, (name, target, src.shape)
                out[target] = src
                used.add(name)
        return out, sorted(set(self.ref_sd) - used), sorted(set(self.agent_sd) - set(out))


def explicit_resolve(model, matching, score_fn):
    sd, ref_unused, agent_unfilled = matching.state_dict()
    if ref_unused or agent_unfilled:
        raise RuntimeError(f"explicit mapping incomplete: reference_unused={ref_unused} unfilled={agent_unfilled}")
    model.load_state_dict(sd, strict=False)
    return [], 1, ref_unused, agent_unfilled


def main():
    grade_dir, original_dir = sys.argv[1:3]
    import kda_padding

    kda_padding.install("--released-padding" not in sys.argv)
    equivalence.Matching = ExplicitMatching
    equivalence.resolve = explicit_resolve
    # Eager from construction: BailingMoeV3Model caches `_use_sdpa` / `_use_flash_attention_2` in __init__ and its
    # MLA layers always run `eager_attention_forward`, so under the sdpa default an unpadded batch gets no causal
    # mask at all. (grade.py sets eager only after building, which is too late for this model.)
    import transformers

    from_config = transformers.AutoModelForCausalLM.from_config
    transformers.AutoModelForCausalLM.from_config = \
        lambda config, **kw: from_config(config, **{"attn_implementation": "eager", **kw})
    import runpy

    sys.argv = ["grade.py", "check", f"{grade_dir}/tiny.json", f"{grade_dir}/out", f"{grade_dir}/report.json",
                "--impl", f"remote:{original_dir}"]
    runpy.run_path(os.path.join(ROOT, "task-template", "tests", "grade.py"), run_name="__main__")


if __name__ == "__main__":
    main()
