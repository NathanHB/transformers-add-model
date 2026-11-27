"""Stage the validated envs as the HF dataset (tasks/ + index.jsonl + README.md).

  python3 scripts/publish_dataset.py <staging-dir>
  hf upload SaylorTwift/transformers-model-envs <staging-dir> . --type dataset --private

An env is included if it validated (data/validation/<m>.json status "valid", or one of the
original 24 validated locally before batch validation existed). Envs are rebuilt first so their
auto-repairs (deselect.txt / skip_checks.txt) are baked into tests/.
"""

import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINAL = ["jais2", "hyperclovax", "mellum", "kolibri1", "slanet", "minicpm3", "flint", "axk1", "solar_open",
            "youtu", "gte", "mimo_v2_flash", "glm_moe_dsa", "pixio", "hrm_text", "jina_embeddings_v3", "uvdoc",
            "eurobert", "deepseek_v32", "deepseek_v4", "kimi_k25", "deepseek_ocr2", "qwen4_exp", "qwen3_5"]


def validation(m):
    path = os.path.join(ROOT, "data", "validation", f"{m}.json")
    return json.load(open(path)) if os.path.isfile(path) else None


def lines(path):
    return [l.strip() for l in open(path)] if os.path.isfile(path) else []


def main(stage):
    picked = [l.split()[0] for l in open(os.path.join(ROOT, "data", "picked.txt")) if l.strip()]
    valid = [m for m in picked if (v := validation(m)) and v["status"] == "valid"
             or (m in ORIGINAL and not validation(m))]
    subprocess.run(["python3", "scripts/build_envs.py", *valid], cwd=ROOT, check=True, capture_output=True)
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(f"{stage}/tasks")
    rows = []
    for m in valid:
        shutil.copytree(os.path.join(ROOT, "envs", m), f"{stage}/tasks/{m}")
        meta = json.load(open(os.path.join(ROOT, "envs", m, "metadata.json")))
        t = os.path.join(ROOT, "envs", m, "tests")
        v = validation(m) or {"status": "valid", "note": "validated locally (null 0, oracle 1)"}
        shared = bool(meta.get("shared_code_changed") or lines(f"{t}/regression.txt") or len(meta.get("models", [m])) > 1)
        rows.append({
            "task": m, "tier": "hard" if shared else "clean", "models": meta.get("models", [m]),
            "pr": meta["pr"], "pr_url": meta["pr_url"], "pr_title": meta["title"], "merged_at": meta["merged_at"],
            "parent_commit": meta["parent_commit"], "merge_commit": meta["merge_commit"],
            "public_api": meta["public_api"], "reference_urls": meta["reference_urls"],
            "oracle_diff": meta["oracle_diff"], "shared_code_changed": meta.get("shared_code_changed", []),
            "targets": [l for l in lines(f"{t}/targets.txt") if l],
            "regression_suites": [l for l in lines(f"{t}/regression.txt") if l],
            "deselected_tests": [l for l in lines(f"{t}/deselect.txt") if l],
            "skipped_checks": [l for l in lines(f"{t}/skip_checks.txt") if l and not l.startswith("#")],
            "fidelity_check": os.path.isdir(f"{t}/checkpoint"),
            "contract_notes": "Model-specific behaviour" in open(os.path.join(ROOT, "envs", m, "instruction.md")).read(),
            "validation": v,
        })
    rows.sort(key=lambda r: r["merged_at"])
    with open(f"{stage}/index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    hard = sum(r["tier"] == "hard" for r in rows)
    card = open(os.path.join(ROOT, "scripts", "dataset_card.md")).read()
    card = card.format(n=len(rows), hard=hard, clean=len(rows) - hard,
                       fidelity=sum(r["fidelity_check"] for r in rows),
                       contracts=sum(r["contract_notes"] for r in rows),
                       regression=sum(bool(r["regression_suites"]) for r in rows),
                       repaired=sum(bool(r["deselected_tests"] or r["skipped_checks"]) for r in rows),
                       first=rows[0]["merged_at"][:7], last=rows[-1]["merged_at"][:7])
    open(f"{stage}/README.md", "w").write(card)

    # Paper variant (scripts/build_paper_envs.py): the valid envs that have a paper.
    found = json.load(open(os.path.join(ROOT, "data", "papers_found.json")))
    with_paper = [m for m in valid if found.get(m, {}).get("papers")
                  or os.path.isfile(os.path.join(ROOT, "data", "papers", f"{m}.txt"))]
    subprocess.run(["python3", "scripts/build_paper_envs.py", *with_paper], cwd=ROOT, check=True, capture_output=True)
    os.makedirs(f"{stage}/tasks_paper")
    by_task = {r["task"]: r for r in rows}
    with open(f"{stage}/index_paper.jsonl", "w") as f:
        for m in sorted(with_paper, key=lambda m: by_task[m]["merged_at"]):
            shutil.copytree(os.path.join(ROOT, "envs_paper", m), f"{stage}/tasks_paper/{m}")
            meta = json.load(open(os.path.join(ROOT, "envs_paper", m, "metadata.json")))
            row = {k: v for k, v in by_task[m].items() if k not in ("fidelity_check", "contract_notes", "validation")}
            row.update(papers=meta["papers"], given_tests=meta["given_tests"],
                       forbidden_hub_repos=meta["forbidden_hub_repos"], held_out_fidelity=meta["held_out_fidelity"])
            f.write(json.dumps(row) + "\n")

    # No-tests variant (scripts/build_notests_envs.py), rebuilt from the paper envs: so far only
    # the envs it was built for.
    notests = sorted(m for m in os.listdir(os.path.join(ROOT, "envs_notests")) if m in with_paper) \
        if os.path.isdir(os.path.join(ROOT, "envs_notests")) else []
    if notests:
        subprocess.run(["python3", "scripts/build_notests_envs.py", *notests], cwd=ROOT, check=True, capture_output=True)
        for m in notests:
            shutil.copytree(os.path.join(ROOT, "envs_notests", m), f"{stage}/tasks_notests/{m}")
    secret = re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|gh[op]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}")
    for dirpath, _, files in os.walk(stage):
        for fn in files:
            if secret.search(open(os.path.join(dirpath, fn), errors="ignore").read()):
                sys.exit(f"secret-like string in {dirpath}/{fn}; not publishing")
    print(f"staged {len(rows)} envs ({hard} hard, {len(rows) - hard} clean) + {len(with_paper)} paper + {len(notests)} no-tests envs in {stage}")


if __name__ == "__main__":
    main(sys.argv[1])
