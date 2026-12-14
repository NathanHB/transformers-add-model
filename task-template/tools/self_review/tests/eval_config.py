"""Evaluate the `config` self-review tool on agent patches (recall vs the judges) and merged PRs (false positives).

  python task-template/tools/self_review/tests/eval_config.py [--work DIR] [--only LABEL...]

For each case: a worktree of .cache/transformers at the PR's parent commit with the patch applied, then
`self_review <model> config` run with a venv that has that tree's dependencies. Judge issues in the categories
the tool covers (config_canonical, released_paths_only) are matched to findings by the identifiers they name.
"""

import argparse
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CACHE = os.path.join(ROOT, ".cache")
K = os.path.expanduser("~/repos/transformers-add-model/data/v2/review_traces/kimi")
B = f"{K}/blind"
VENV = {"minimax_m2": "solar_open-tree", "deepseek_v4": "minicpm3-ref", "solar_open": "solar_open-tree",
        "minicpm3": "minicpm3-ref"}
CATEGORIES = {"config_canonical", "released_paths_only"}

CASES = [  # label, model, patch ("oracle" = the merged PR), judge answers
    ("mm-r0", "minimax_m2", f"{K}/minimax_m2/agent.patch", [f"{B}/r00.answer.json"]),
    ("mm-r1", "minimax_m2", f"{K}/minimax_m2_revise/agent.patch", [f"{B}/r03.answer.json"]),
    ("mm-r2", "minimax_m2", f"{K}/minimax_m2_revise2/agent.patch", [f"{B}/r04.answer.json"]),
    ("mm-r3", "minimax_m2", f"{K}/minimax_m2_revise3/agent.patch", [f"{B}/r05.answer.json"]),
    ("mm-r4", "minimax_m2", f"{K}/minimax_m2_revise4/agent.patch", [f"{B}/r07.answer.json"]),
    ("mm-r5", "minimax_m2", f"{K}/minimax_m2_revise5/agent.patch", [f"{B}/r08.answer.json"]),
    ("ds-run2", "deepseek_v4", f"{K}/deepseek_v4/agent.patch", [f"{B}/r01.answer.json"]),
    ("ds-pi3", "deepseek_v4", f"{K}/deepseek_v4_pi3/agent.patch", [f"{B}/r02.answer.json"]),
    ("ds-r1", "deepseek_v4", f"{K}/deepseek_v4_revise/agent.patch", [f"{B}/r06.answer.json", f"{B}/kimi/r06.answer.json"]),
    *[(f"ds-r{n}", "deepseek_v4", f"{K}/deepseek_v4_revise{n}/agent.patch", [f"{B}/kimi/deepseek_v4_r{n}.answer.json"])
      for n in range(2, 7)],
    ("mm-merged", "minimax_m2", "oracle", []),
    ("ds-merged", "deepseek_v4", "oracle", []),
    ("solar-merged", "solar_open", "oracle", []),
    ("minicpm3-merged", "minicpm3", "oracle", []),
]


def sh(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def tree(work, label, model, patch):
    spec = json.load(open(f"{ROOT}/models/{model}.json"))
    path = os.path.join(work, label)
    if not os.path.isdir(path):
        sh("git", "-C", f"{CACHE}/transformers", "worktree", "add", "-q", "-f", "--detach", path, spec["parent"])
        patches = [f"{ROOT}/tasks/{model}/solution/oracle.patch"] if patch == "oracle" else [patch]
        if patch == "oracle" and os.path.isfile(f"{ROOT}/tasks/{model}/solution/reference_fix.patch"):
            patches.append(f"{ROOT}/tasks/{model}/solution/reference_fix.patch")
        for p in patches:
            r = sh("git", "-C", path, "apply", "--binary", p)
            if r.returncode:
                raise RuntimeError(f"{label}: {r.stderr[:300]}")
    return path, spec["parent"]


def idents(text):
    return {t for t in re.findall(r"`([A-Za-z_][\w.]*)`|\b([a-z]+(?:_[a-z0-9]+)+)\b", text) for t in t if t}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", default=os.path.join(CACHE, "work", "config-eval"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    results = {}
    for label, model, patch, answers in CASES:
        if a.only and label not in a.only:
            continue
        path, base = tree(a.work, label, model, patch)
        py = f"{CACHE}/venvs/{VENV[model]}/bin/python"
        t0 = time.time()
        r = sh(py, os.path.join(ROOT, "task-template/tools/self_review"), model, "config", "--repo", path, "--base", base,
               "--config", f"{ROOT}/tasks/{model}/tests/config.json", "--json")
        secs = round(time.time() - t0, 1)
        try:
            findings = json.loads(r.stdout)
        except json.JSONDecodeError:
            findings = [{"kind": "TOOL_CRASH", "where": "", "what": (r.stderr or r.stdout)[-600:]}]
        issues = [i for f in answers if os.path.isfile(f) for i in json.load(open(f)).get("issues", [])
                  if i.get("item") in CATEGORIES]
        text = " ".join(f"{f['where']} {f['what']}" for f in findings)
        matched = [i for i in issues if idents(i.get("what", "")) & idents(text)]
        kinds = {}
        for f in findings:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        results[label] = {"seconds": secs, "kinds": kinds, "findings": findings, "judge_issues": len(issues),
                          "matched": len(matched),
                          "unmatched": [i["what"][:160] for i in issues if i not in matched]}
        print(f"{label:<16} {secs:6.1f}s  findings {kinds}  judge {len(matched)}/{len(issues)}", flush=True)
    json.dump(results, open(os.path.join(a.work, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
