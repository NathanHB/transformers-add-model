"""Catalog of the configuration classes of a repository snapshot, for the review judge's config pass.

  python reviewer-agent/config_catalog.py <snapshot dir> [--exclude-model M] [--out FILE]   -> markdown (default stdout)

One line per config class defined in src/transformers/models/*/configuration_*.py (generated or hand-written):
class, parent, model_type, file, and its fields, with the ones reviewers ask about flagged first (per-layer
schedules such as layer_types / mlp_layer_types, rope handling, attention-shape fields, MoE fields, attribute_map,
BC / hub-key handling in __init__ / __post_init__). The judge greps it to say "inherit XConfig", "derive per-layer
values from layer_types instead of duplicating fields", "no hub-key handling in a new config". The model under review
is left out (no leak of its merged design).
"""

import argparse
import ast
import os
import re

NOTABLE = ["layer_types", "mlp_layer_types", "rope_parameters", "rope_scaling", "rope_theta", "partial_rotary_factor",
           "sliding_window", "head_dim", "v_head_dim", "num_key_value_heads", "attention_bias", "n_routed_experts",
           "num_local_experts", "num_experts", "num_experts_per_tok", "n_shared_experts", "moe_intermediate_size",
           "first_k_dense_replace", "n_group", "topk_group", "routed_scaling_factor", "norm_topk_prob",
           "q_lora_rank", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "attention_sink", "sinks",
           "tie_word_embeddings", "base_model_ep_plan"]
BC = re.compile(r"kwargs\.pop\(|backward.compat|\bBC\b", re.I)


def fields_of(cls):
    """Field names: class-level annotated fields (dataclass-style configs) and self.x assignments in __init__."""
    out = []
    for n in cls.body:
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            out.append(n.target.id)
        elif isinstance(n, ast.FunctionDef) and n.name == "__init__":
            for s in ast.walk(n):
                if isinstance(s, ast.Assign):
                    for t in s.targets:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            out.append(t.attr)
    seen, uniq = set(), []
    for f in out:
        if f not in seen and not f.startswith("_"):
            seen.add(f)
            uniq.append(f)
    return uniq


def scan(snap, exclude_model=None):
    root = os.path.join(snap, "src", "transformers", "models")
    rows = []
    for model in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if model == exclude_model:
            continue
        d = os.path.join(root, model)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not (f.startswith("configuration_") and f.endswith(".py")):
                continue
            path = os.path.join(d, f)
            src = open(path, errors="replace").read()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            lines = src.splitlines()
            for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
                bases = [ast.unparse(b) for b in cls.bases]
                if not any("Config" in b for b in bases):
                    continue
                mt = next((ast.unparse(n.value).strip("'\"") for n in cls.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "model_type" for t in n.targets)), None)
                fs = fields_of(cls)
                notable = [x for x in NOTABLE if x in fs]
                body = "\n".join(lines[cls.lineno - 1:cls.end_lineno])
                flags = []
                if re.search(r"^\s*attribute_map\s*=", body, re.M):
                    flags.append("attribute_map")
                if BC.search(body):
                    flags.append("BC/hub-key handling")
                if "__post_init__" in body:
                    flags.append("__post_init__")
                if "validate_architecture" in body:
                    flags.append("validate_architecture")
                per_type = sorted({x for x in fs if re.match(r"(swa|sliding|global|full|local)_", x) and x not in NOTABLE})
                rows.append({"cls": cls.name, "bases": bases, "model_type": mt,
                             "file": os.path.relpath(path, snap) + f":{cls.lineno}", "notable": notable,
                             "per_type": per_type, "flags": flags, "n_fields": len(fs)})
    return rows


def render(rows):
    out = ["# Configuration classes in this repository", "",
           "Each line: `Class(parent)` model_type | file:line | notable fields | per-layer-type duplicates | flags |",
           "number of fields. Use it to pick the config a new model should inherit (closest field set, same rope /",
           "attention / MoE mechanisms), and to see how existing configs express per-layer schedules (`layer_types`,",
           "`mlp_layer_types`) instead of duplicated `swa_*` / `global_*` fields. Every class listed exists here.", ""]
    for r in rows:
        out.append(f"- `{r['cls']}({', '.join(r['bases'])})` {r['model_type'] or '-'} | {r['file']} | "
                   f"{', '.join(r['notable']) or '-'} | {', '.join(r['per_type']) or '-'} | "
                   f"{', '.join(r['flags']) or '-'} | {r['n_fields']}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("snap")
    a.add_argument("--exclude-model")
    a.add_argument("--out")
    a = a.parse_args()
    text = render(scan(a.snap, a.exclude_model))
    (open(a.out, "w").write(text) if a.out else print(text))
