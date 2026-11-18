"""What the Transformers Block Atlas says about a model-addition diff, precomputed for the review judge.

  python atlas_brief.py <patch> <repo at the starting commit> <atlas dir> [--exclude <model>] > brief.md

The atlas (atlas.json: Arthur's Block Atlas) groups every model's blocks (attention, mlp, moe, router, norm,
rotary, layer, ...) into variants by features (rope kind, qk_norm, sinks, router scoring, ...). For each class
the diff's modular files define, the brief gives the parent it inherits, that parent's variant and tag, and
the other models in the same variant that exist in the starting commit, with where their block lives: the
candidates a reviewer checks before accepting a re-written or patched block. It also lists every variant of
the kinds involved, so a closer variant than the parent's can be spotted.

The atlas is coarse (a variant can hold 100+ models) and was built in 2026-08: models it doesn't know are
listed as such, and only models present in the starting commit are offered.
"""

import argparse
import ast
import difflib
import json
import os
import re
from functools import lru_cache

# Class-name suffix -> atlas block kind.
KINDS = [("DecoderLayer", "layer"), ("EncoderLayer", "layer"), ("Layer", "layer"), ("Attention", "attention"),
         ("SparseMoeBlock", "moe"), ("MoeBlock", "moe"), ("MoE", "moe"), ("Moe", "moe"), ("Experts", "moe"),
         ("TopKRouter", "router"), ("Router", "router"), ("Gate", "router"), ("MLP", "mlp"), ("FeedForward", "mlp"),
         ("RotaryEmbedding", "rotary"), ("RMSNorm", "norm"), ("LayerNorm", "norm"), ("Norm", "norm")]
TOP = 10


def kind_of(name):
    return next((k for suffix, k in KINDS if name.endswith(suffix)), None)


def as_list(x):
    return x if isinstance(x, list) else [x]


def modular_classes(patch):
    """(model, [(class, base, base_model)]) for each modular file the patch adds or changes."""
    out = []
    for chunk in re.split(r"(?m)^(?=diff --git )", patch):
        m = re.match(r"diff --git a/src/transformers/models/([^/]+)/modular_\1\.py", chunk)
        if not m:
            continue
        added = "\n".join(l[1:] for l in chunk.splitlines() if l.startswith("+") and not l.startswith("+++"))
        imported = {}
        for mod, wrapped, single in re.findall(r"^from \.\.(\w+)\.\w+ import (?:\(([^)]*)\)|(.+))$", added, re.M):
            for n in re.split(r",", wrapped or single):
                n = n.split(" as ")[-1].strip()
                if n:
                    imported[n] = mod
        try:  # a new modular file is all added lines
            tree = ast.parse(added)
        except SyntaxError:
            tree = None
        sources = {}
        if tree:
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    overrides = any(isinstance(b, (ast.FunctionDef, ast.Assign, ast.AnnAssign)) for b in node.body)
                    sources[node.name] = (ast.get_source_segment(added, node), overrides)
        classes = []
        for cls, bases in re.findall(r"^class (\w+)\(([^)]*)\)", added, re.M):
            base = next((b.strip() for b in bases.split(",") if b.strip() in imported), None)
            src, overrides = sources.get(cls, ("", True))
            classes.append((cls, base, imported.get(base), src, overrides))
        out.append((m.group(1), classes))
    return out


@lru_cache(maxsize=None)
def file_classes(path):
    """{class name: (line, source)} of a modeling file."""
    try:
        text = open(path, errors="ignore").read()
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return {}
    return {n.name: (n.lineno, ast.get_source_segment(text, n)) for n in tree.body if isinstance(n, ast.ClassDef)}


def candidates(repo, models, kind, role, source):
    """(similarity, 'Class (path:line)') for the classes of `kind` (or ending in `role`) in `models`, closest first."""
    found = []
    for model in models:
        path = os.path.join(repo, "src", "transformers", "models", model, f"modeling_{model}.py")
        for name, (line, src) in file_classes(path).items():
            if (kind and kind_of(name) == kind) or (role and name.endswith(role)):
                ratio = difflib.SequenceMatcher(None, source.splitlines(), src.splitlines(), autojunk=False).ratio()
                found.append((round(ratio, 2), f"{name} ({os.path.relpath(path, repo)}:{line})"))
    return sorted(found, reverse=True)


def brief(patch, repo, atlas_dir, exclude=()):
    a = json.load(open(os.path.join(atlas_dir, "atlas.json")))
    present = set(os.listdir(os.path.join(repo, "src", "transformers", "models")))
    lines = ["## What the Block Atlas says about this diff", ""]
    kinds_used = set()
    for model, classes in modular_classes(patch):
        lines.append(f"### `modular_{model}.py`")
        for cls, base, base_model, source, overrides in classes:
            if not overrides:
                continue  # `class X(Parent): pass` and the like: nothing to review
            kind = kind_of(cls)
            # not an atlas block kind: compare with classes of the parent's role (e.g. `...Encoder`), else the class's
            last_word = re.search(r"[A-Z][a-z]+[A-Z]*$", base or cls)
            role = (last_word.group(0) if last_word else (base or cls)) if not kind else None
            parent = f"inherits `{base}` from `{base_model}`" if base else "inherits no other model's class"
            owners = as_list(a["models"].get(base_model, {}).get(kind)) if kind and base_model in a["models"] else []
            owners = [o for o in owners if o]
            if not owners:  # not covered by the atlas: rank every class of the same role in the starting commit
                pool = sorted(present - set(exclude))
                ranked = candidates(repo, pool, kind, role if not kind else None, source)[:TOP]
                what = kind or f"`...{role}`"
                lines.append(f"- `{cls}` ({what}, overrides methods) {parent}; the atlas doesn't cover it. Closest existing "
                             f"{what} classes by code:")
                lines += [f"    - {r:.2f} {c}" for r, c in ranked]
                continue
            kinds_used.add(kind)
            for owner in owners:
                variant = next((v for v in a["kinds"][kind] if v["owner"] == owner), None)
                if variant is None:
                    continue
                members = [m for m in variant.get("models", []) if m in present and m not in exclude]
                ranked = candidates(repo, members, kind, None, source)[:TOP]
                lines.append(f"- `{cls}` ({kind}, overrides methods) {parent}: atlas variant `{owner}` "
                             f"(`{a['tags'][kind].get(owner)}`), {variant['n']} models, {len(members)} in the starting "
                             f"commit. Closest to this class's code:")
                lines += [f"    - {r:.2f} {c}" for r, c in ranked]
        lines.append("")
    for kind in sorted(kinds_used):
        axes = a.get("axes", {}).get(kind) if "axes" in a else None
        lines.append(f"### All `{kind}` variants" + (f" (tag axes: {' | '.join(axes)})" if axes else ""))
        for v in sorted(a["kinds"][kind], key=lambda v: -v["n"]):
            loc = a["code"].get(kind, {}).get(v["owner"], {})
            lines.append(f"- `{v['owner']}` n={v['n']}: `{v['tag']}`" + (f" ({loc.get('cls')})" if loc.get("cls") else ""))
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("patch")
    p.add_argument("repo")
    p.add_argument("atlas")
    p.add_argument("--exclude", nargs="*", default=[], help="models to leave out (e.g. the one under review)")
    a = p.parse_args()
    print(brief(open(a.patch).read(), a.repo, a.atlas, set(a.exclude)))


if __name__ == "__main__":
    main()
