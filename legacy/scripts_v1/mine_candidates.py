"""Merged "add ..." PRs (data/prs_add.json, from `gh pr list`) -> candidates.jsonl.

A PR is a model addition if its (squash) merge commit adds
src/transformers/models/<name>/ with modular_<name>.py and
tests/models/<name>/test_modeling_<name>.py. File lists come from the local
blobless clone, so no per-PR API calls.
"""

import json
import re
import subprocess
import sys

REPO = "transformers"

# Registrations every model addition is expected to touch.
USUAL = [
    r"^src/transformers/models/auto/",
    r"^src/transformers/models/__init__\.py$",
    r"^docs/source/",
    r"^src/transformers/conversion_mapping\.py$",
    r"^utils/rules\.toml$",
    r"^utils/fetch_hub_objects_for_ci\.py$",
    r"^utils/check_.*\.py$",  # allowlists like check_config_attributes / check_repo
    r"^utils/.*\.txt$",
    r"^src/transformers/__init__\.py$",
    r"^tests/models/[^/]+/__init__\.py$",
    r"^tests/fixtures/",
]


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout


def classify(pr):
    sha = (pr.get("mergeCommit") or {}).get("oid")
    if not sha:
        return None
    try:
        parent = git("rev-parse", f"{sha}^").strip()
        rows = [l.split("\t") for l in git("diff", "--name-status", "--no-renames", parent, sha).splitlines()]
    except subprocess.CalledProcessError:
        return None
    added = {p for s, p in rows if s == "A"}
    files = [p for _, p in rows]
    models = sorted({m.group(1) for p in added if (m := re.match(r"src/transformers/models/([^/]+)/modeling_", p))})
    models = [m for m in models if f"src/transformers/models/{m}/__init__.py" in added]
    if not models:
        return None
    name = models[0]
    mdir, tdir = f"src/transformers/models/{name}/", f"tests/models/{name}/"
    has_modular = f"{mdir}modular_{name}.py" in added
    has_tests = f"{tdir}test_modeling_{name}.py" in added
    outside = [
        f for f in files
        if not any(f.startswith(f"src/transformers/models/{m}/") or f.startswith(f"tests/models/{m}/") for m in models)
        and not any(re.match(r, f) for r in USUAL)
    ]
    reasons = []
    if len(models) > 1:
        reasons.append(f"adds {len(models)} model dirs")
    if not has_modular:
        reasons.append("no modular file")
    if not has_tests:
        reasons.append("no test_modeling file")
    if outside:
        reasons.append(f"{len(outside)} files outside model dir/registrations")
    if pr["additions"] > 4000:
        reasons.append(f"large (+{pr['additions']})")
    return {
        "pr": pr["number"],
        "url": f"https://github.com/huggingface/transformers/pull/{pr['number']}",
        "title": pr["title"],
        "model": name,
        "models": models,
        "merged_at": pr["mergedAt"],
        "merge_commit": sha,
        "parent_commit": parent,
        "files_changed": len(files),
        "additions": pr["additions"],
        "deletions": pr["deletions"],
        "has_modular": has_modular,
        "has_tests": has_tests,
        "outside_files": outside,
        "clean": not reasons,
        "messy_reasons": reasons,
    }


def main():
    prs = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data/prs_add.json"))
    out = [c for pr in prs if pr["additions"] > 300 and (c := classify(pr))]
    out.sort(key=lambda c: (not c["clean"], c["additions"]))
    with open("candidates.jsonl", "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    clean = [c for c in out if c["clean"]]
    print(f"searched={len(prs)} model_additions={len(out)} clean={len(clean)}")
    for c in out:
        print(f"{'CLEAN' if c['clean'] else 'messy'} #{c['pr']} {c['model']:<24} +{c['additions']:<6} {'; '.join(c['messy_reasons'])}")


if __name__ == "__main__":
    main()
