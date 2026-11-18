"""Regression check: the auto classes still resolve every existing model the same way.

  python auto_mappings_check.py <repo> <starting commit> <env.json>

Parses the `*_MAPPING_NAMES` tables of src/transformers/models/auto/*.py (model type -> config, model, tokenizer,
processor... class names) statically, at the starting commit and in the working tree. Every entry that existed
must be unchanged and still present, except the changes the merged PR made itself (env.json
`allowed_mapping_changes`, "<table>:<model type>"). New entries are fine. Exit 1 on any other change.
"""

import ast
import json
import os
import subprocess
import sys

AUTO = "src/transformers/models/auto"


def _entries(value):
    """(model type, value) pairs of a literal table: a dict, a list of pairs, OrderedDict(...) / dict(...) of
    either (positional or **{...}), nested."""
    if isinstance(value, ast.Call):
        found = {}
        for arg in list(value.args) + [k.value for k in value.keywords if k.arg is None]:
            found.update(_entries(arg))
        return found
    found = {}
    if isinstance(value, (ast.List, ast.Tuple)):
        for elt in value.elts:
            if isinstance(elt, ast.Tuple) and len(elt.elts) == 2:
                try:
                    found[ast.literal_eval(elt.elts[0])] = ast.dump(elt.elts[1])
                except ValueError:
                    pass
    elif isinstance(value, ast.Dict):
        for k, v in zip(value.keys, value.values):
            if k is None:  # **other_table inside a dict literal
                found.update(_entries(v))
                continue
            try:
                found[ast.literal_eval(k)] = ast.dump(v)
            except (ValueError, TypeError):
                pass
    return found


def tables(sources):
    """{table name: {model type: value}} from {path: source text}. A table can be built across files and
    statements (generated auto_mappings.py, then `.update({...})`, re-wrapped in OrderedDict): entries
    accumulate."""
    out = {}
    for text in sources.values():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = [t.id for t in targets if isinstance(t, ast.Name) and t.id.endswith("MAPPING_NAMES")]
                for name in names:
                    out.setdefault(name, {}).update(_entries(node.value))
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                  and isinstance(node.func.value, ast.Name) and node.func.value.id.endswith("MAPPING_NAMES")):
                out.setdefault(node.func.value.id, {}).update(_entries(node))
    return out


def sources_at(repo, rev):
    files = subprocess.run(["git", "-C", repo, "ls-tree", "--name-only", rev, f"{AUTO}/"], capture_output=True,
                           text=True, check=True).stdout.split()
    return {f: subprocess.run(["git", "-C", repo, "show", f"{rev}:{f}"], capture_output=True, text=True).stdout
            for f in files if f.endswith(".py")}


def sources_in(repo):
    d = os.path.join(repo, AUTO)
    return {f"{AUTO}/{f}": open(os.path.join(d, f), errors="ignore").read() for f in os.listdir(d) if f.endswith(".py")}


def changes(before, after):
    """Existing entries (table:model type) that changed or disappeared."""
    out = []
    for table, entries in before.items():
        new = after.get(table, {})
        for key, value in entries.items():
            if new.get(key) != value:
                out.append(f"{table}:{key}")
    return sorted(out)


def main(repo, base, env_path):
    allowed = set(json.load(open(env_path)).get("allowed_mapping_changes", []))
    broken = [c for c in changes(tables(sources_at(repo, base)), tables(sources_in(repo))) if c not in allowed]
    if broken:
        print(f"{len(broken)} existing auto-mapping entries changed or removed (existing models now resolve differently):")
        print("\n".join(f"  {c}" for c in broken[:50]))
        return 1
    print("auto mappings: every existing entry unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
