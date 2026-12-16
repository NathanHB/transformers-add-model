"""The two catalogs the reviewer reads next to the PR, built from the repository snapshot under review. Neither lists the
model under review (no leak of its merged design).

- atlas(): transformers' block classes (MLP, norm, attention, decoder layer, rotary, experts, router, MoE block) with
  their parents and the canonical bases other models inherit. Source: atlas.json, from itazap's canonical atlas
  (huggingface.co/spaces/itazap/canonical-atlas, built 2026-11-04 from transformers PR #49266). The atlas describes a
  future tree, so only the classes the snapshot defines are kept.
- configs(): every configuration class, its parent, model_type and the fields reviewers ask about.
"""
import ast
import json
import os
import re

ATLAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "atlas.json")


# ------------------------------------------------------------------------------------------------ block classes

def atlas(snap, model, canonical_only=False):
    names = classes_defined(snap)
    out = ["# Canonical block classes in this repository (from the canonical atlas)", "",
           "Each line: `Class` (model) <- parent | canonical: what it is | facets | adds / changes vs parent | file.",
           "Classes marked CANONICAL are the bases other models inherit. Use these to pick the parent a new class",
           "should inherit, and override only the delta. Every class listed here exists in this repository.", ""]
    for kind, v in json.load(open(ATLAS))["kinds"].items():
        nodes = [x for x in v["nodes"] if x["id"] in names and x.get("model") != model
                 and (x.get("canonical") or not canonical_only)]
        if not nodes:
            continue
        nodes.sort(key=lambda x: (not x.get("canonical"), x["id"]))
        out += [f"## {v['label']} ({kind}; facets: {', '.join(v['axes'])})", ""]
        for x in nodes:
            parent = x.get("parent")
            parent = parent if parent in names else (f"{parent} [not in this tree]" if parent else x.get("base") or "-")
            delta = []
            if x.get("added"):
                delta.append("adds " + ", ".join(x["added"][:8]))
            if x.get("changed"):
                delta.append("changes " + ", ".join(x["changed"][:8]))
            if x.get("removed"):
                delta.append("removes " + ", ".join(x["removed"][:6]))
            canonical = f"CANONICAL: {x['canonical']}" if x.get("canonical") else ""
            out.append(f"- `{x['id']}` ({x['model']}) <- {parent} | {canonical} | {'; '.join(x.get('facets') or [])} | "
                       f"{'; '.join(delta) or 'no structural change'} | {x['file']}")
        out.append("")
    return "\n".join(out)


def classes_defined(snap):
    names = set()
    for d, _, files in os.walk(os.path.join(snap, "src", "transformers", "models")):
        for f in files:
            if f.endswith(".py"):
                names |= set(re.findall(r"^class (\w+)\(", open(os.path.join(d, f), errors="replace").read(), re.M))
    return names


# ------------------------------------------------------------------------------------------------ config classes

# the fields reviewers ask about, listed first
NOTABLE = ["layer_types", "mlp_layer_types", "rope_parameters", "rope_scaling", "rope_theta", "partial_rotary_factor",
           "sliding_window", "head_dim", "v_head_dim", "num_key_value_heads", "attention_bias", "n_routed_experts",
           "num_local_experts", "num_experts", "num_experts_per_tok", "n_shared_experts", "moe_intermediate_size",
           "first_k_dense_replace", "n_group", "topk_group", "routed_scaling_factor", "norm_topk_prob",
           "q_lora_rank", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "attention_sink", "sinks",
           "tie_word_embeddings", "base_model_ep_plan"]


def configs(snap, model):
    out = ["# Configuration classes in this repository", "",
           "Each line: `Class(parent)` model_type | file:line | notable fields | per-layer-type duplicates | flags |",
           "number of fields. Use it to pick the config a new model should inherit (closest field set, same rope /",
           "attention / MoE mechanisms), and to see how existing configs express per-layer schedules (`layer_types`,",
           "`mlp_layer_types`) instead of duplicated `swa_*` / `global_*` fields. Every class listed exists here.", ""]
    root = os.path.join(snap, "src", "transformers", "models")
    for m in sorted(os.listdir(root)):
        if m == model or not os.path.isdir(os.path.join(root, m)):
            continue
        for f in sorted(os.listdir(os.path.join(root, m))):
            if f.startswith("configuration_") and f.endswith(".py"):
                out += config_lines(os.path.join(root, m, f), snap)
    return "\n".join(out) + "\n"


def config_lines(path, snap):
    src = open(path, errors="replace").read()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lines = []
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        bases = [ast.unparse(b) for b in cls.bases]
        if not any("Config" in b for b in bases):
            continue
        model_type = next((ast.unparse(n.value).strip("'\"") for n in cls.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == "model_type" for t in n.targets)), None)
        fields = fields_of(cls)
        body = "\n".join(src.splitlines()[cls.lineno - 1:cls.end_lineno])
        flags = [name for name, found in [
            ("attribute_map", re.search(r"^\s*attribute_map\s*=", body, re.M)),
            ("BC/hub-key handling", re.search(r"kwargs\.pop\(|backward.compat|\bBC\b", body, re.I)),
            ("__post_init__", "__post_init__" in body),
            ("validate_architecture", "validate_architecture" in body)] if found]
        notable = [x for x in NOTABLE if x in fields]
        per_type = sorted({x for x in fields if re.match(r"(swa|sliding|global|full|local)_", x) and x not in NOTABLE})
        lines.append(f"- `{cls.name}({', '.join(bases)})` {model_type or '-'} | {os.path.relpath(path, snap)}:{cls.lineno} | "
                     f"{', '.join(notable) or '-'} | {', '.join(per_type) or '-'} | {', '.join(flags) or '-'} | {len(fields)}")
    return lines


def fields_of(cls):
    """Annotated class fields (dataclass-style configs) and self.x assignments in __init__, in order."""
    fields = []
    for n in cls.body:
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
            fields.append(n.target.id)
        elif isinstance(n, ast.FunctionDef) and n.name == "__init__":
            fields += [t.attr for s in ast.walk(n) if isinstance(s, ast.Assign) for t in s.targets
                       if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"]
    return [f for f in dict.fromkeys(fields) if not f.startswith("_")]
