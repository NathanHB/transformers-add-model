"""Catalog of transformers' block classes for a repository snapshot, from itazap's canonical atlas.

  python reviewer-agent/atlas_catalog.py <snapshot dir> [--exclude-model M] [--out FILE]   -> markdown (default stdout)
  python reviewer-agent/atlas_catalog.py --coverage <commit> [...]                           -> counts per commit (git grep)

Source: https://huggingface.co/spaces/itazap/canonical-atlas `atlas.json` (built 2026-11-04 from the open transformers
PR #49266, branch modular_cleanup @5db0319): inheritance trees of MLP / norm / attention / decoder layer / RoPE /
experts / router / MoE block classes, each with its structural facets and what it adds or changes vs its parent;
~230 are marked canonical (a base other classes should inherit). The atlas describes a future tree, so the catalog
keeps only the classes defined in the given snapshot, and drops the model under review (no leak of its merged
design). Parents are shown only when they exist in the snapshot too.
"""

import argparse
import json
import os
import re
import subprocess
import sys

ATLAS = os.environ.get("ATLAS_JSON", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "atlas.json"))
CLASS_RE = re.compile(r"^class (\w+)\(", re.M)


def atlas():
    return json.load(open(ATLAS))


def defined_in_snapshot(snap):
    names = set()
    root = os.path.join(snap, "src", "transformers", "models")
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".py"):
                names |= set(CLASS_RE.findall(open(os.path.join(d, f), errors="replace").read()))
    return names


def defined_at_commit(git, commit):
    r = subprocess.run(["git", "-C", git, "grep", "-h", "-o", "-E", r"^class [A-Za-z0-9_]+\(", commit, "--",
                        "src/transformers/models"], capture_output=True, text=True)
    return set(re.findall(r"class (\w+)\(", r.stdout))


def render(names, exclude_model=None, canonical_only=False):
    a = atlas()
    out = ["# Canonical block classes in this repository (from the canonical atlas)", "",
           "Each line: `Class` (model) <- parent | canonical: what it is | facets | adds / changes vs parent | file.",
           "Classes marked CANONICAL are the bases other models inherit. Use these to pick the parent a new class",
           "should inherit, and override only the delta. Every class listed here exists in this repository.", ""]
    n_total = n_can = 0
    for kind, v in a["kinds"].items():
        nodes = [x for x in v["nodes"] if x["id"] in names and x.get("model") != exclude_model
                 and (x.get("canonical") or not canonical_only)]
        if not nodes:
            continue
        nodes.sort(key=lambda x: (not x.get("canonical"), x["id"]))
        out += [f"## {v['label']} ({kind}; facets: {', '.join(v['axes'])})", ""]
        for x in nodes:
            par = x.get("parent")
            par = par if par in names else (f"{par} [not in this tree]" if par else x.get("base") or "-")
            delta = []
            if x.get("added"):
                delta.append("adds " + ", ".join(x["added"][:8]))
            if x.get("changed"):
                delta.append("changes " + ", ".join(x["changed"][:8]))
            if x.get("removed"):
                delta.append("removes " + ", ".join(x["removed"][:6]))
            can = f"CANONICAL: {x['canonical']}" if x.get("canonical") else ""
            out.append(f"- `{x['id']}` ({x['model']}) <- {par} | {can} | {'; '.join(x.get('facets') or [])} | "
                       f"{'; '.join(delta) or 'no structural change'} | {x['file']}")
            n_total += 1
            n_can += bool(x.get("canonical"))
        out.append("")
    return "\n".join(out), n_total, n_can


def coverage(git, commits):
    a = atlas()
    can = {x["id"] for v in a["kinds"].values() for x in v["nodes"] if x.get("canonical")}
    allids = {x["id"] for v in a["kinds"].values() for x in v["nodes"]}
    for c in commits:
        names = defined_at_commit(git, c)
        print(f"{c[:10]} atlas classes present {len(allids & names)}/{len(allids)}, canonical {len(can & names)}/{len(can)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("snap", nargs="?")
    p.add_argument("--exclude-model")
    p.add_argument("--out")
    p.add_argument("--coverage", nargs="*")
    a = p.parse_args()
    if a.coverage is not None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
        from common import GIT
        coverage(GIT, a.coverage)
        sys.exit(0)
    text, n, c = render(defined_in_snapshot(a.snap), a.exclude_model)
    if a.out:
        open(a.out, "w").write(text)
        print(f"{n} classes ({c} canonical), {len(text) // 1000} KB")
    else:
        print(text)
