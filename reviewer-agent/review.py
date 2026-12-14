"""Review an agent's model addition the way a transformers maintainer would.

  python3 reviewer-agent/review.py <trial dir> [<trial dir> ...] [--jobs N]

A trial dir is a Harbor trial of a v1 task (<model>__<id>/, with verifier/agent.patch: the agent's whole diff against
the task's starting commit). For each, the reviewer gets a read-only snapshot of transformers at that commit with the
patch applied, and Claude Sonnet (`claude -p`, read-only tools) reviews the whole PR, as a reviewer sees it on GitHub,
in four focused passes then a merge (max_judge.py): reuse of existing classes (with the canonical atlas), the config,
tests / docs / the rest, and the maintainers' rulebook rule by rule (rulebook/). It is told the repo checks already
passed. Every issue names where, what, what to do instead, and the repository lines that confirm it.

Writes <trial dir>/review.json ({"issues": [{item, severity, where, what, instead, evidence, pass}], ...}) and prints
the issue count and review load (blocking 4, major 2, nit 0.5). About $2 and a few minutes per trial; --jobs N runs N
at once (4 Claude calls each).
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import max_judge  # noqa: E402
from build import REPO, ensure_commits  # noqa: E402  (the transformers history build.py keeps)

LOAD = {"blocking": 4, "major": 2, "nit": 0.5}


def review(trial):
    trial = os.path.abspath(trial)
    m = os.path.basename(trial.rstrip("/")).split("__")[0]
    patch = os.path.join(trial, "verifier", "agent.patch")
    parent = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))["parent"]
    ensure_commits(parent)
    snap = tempfile.mkdtemp(prefix=f"review_{m}_")
    try:
        subprocess.run(f"git -C {REPO} archive {parent} | tar -x -C {snap}", shell=True, check=True)
        subprocess.run(["git", "apply", "--whitespace=nowarn", "--reject", patch], cwd=snap, capture_output=True)
        changed = [line.split(" b/", 1)[1] for line in open(patch, errors="replace") if line.startswith("diff --git ")]
        generated = [p for p in changed if p.endswith(".py") and os.path.isfile(os.path.join(snap, p))
                     and "automatically generated from" in open(os.path.join(snap, p), errors="replace").read(600)]
        out = os.path.join(trial, "review.json")
        rc, log, cost = max_judge.review(patch, m, snap, [], generated, out, model="sonnet", rulebook=True,
                                         full_pr=True)
        if rc:
            return f"{m}: review failed: {log[:300]}"
        issues = json.load(open(out))["issues"]
        load = sum(LOAD.get(str(i.get("severity")).lower(), 0) for i in issues)
        return f"{m}: {len(issues)} issues, review load {load:g}, ${cost:.2f} -> {out}"
    finally:
        shutil.rmtree(snap, ignore_errors=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trials", nargs="+")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    trials = [t for pat in a.trials for t in (glob.glob(pat) or [pat])]
    with ThreadPoolExecutor(a.jobs) as ex:
        for line in ex.map(review, trials):
            print(line, flush=True)
