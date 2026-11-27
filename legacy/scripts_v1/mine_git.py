"""Model additions from git history (any PR title) -> candidates.jsonl.

  python3 scripts/mine_git.py [--since 2024-10-01]

Walks first-parent commits on main (squash merges, one per PR) that add a
src/transformers/models/<x>/modeling_*.py, and classifies each with the same rules as
mine_candidates.py (new model dir + modular file + test_modeling file). Merges with the
existing candidates.jsonl, keyed by PR number.
"""

import argparse
import json
import os
import re
import subprocess

from mine_candidates import classify, git

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def commits(since: str) -> list[dict]:
    out = git("log", "--first-parent", "main", "--diff-filter=A", f"--since={since}",
              "--format=%H|%cI|%s", "--", "src/transformers/models/*/modeling_*.py")
    found = []
    for line in out.splitlines():
        sha, date, subject = line.split("|", 2)
        pr = re.search(r"\(#(\d+)\)\s*$", subject)
        if not pr:
            continue
        stat = git("diff", "--shortstat", f"{sha}^", sha)
        add = int((re.search(r"(\d+) insertion", stat) or [0, 0])[1])
        dele = int((re.search(r"(\d+) deletion", stat) or [0, 0])[1])
        found.append({"number": int(pr.group(1)), "title": re.sub(r"\s*\(#\d+\)\s*$", "", subject),
                      "mergedAt": date, "mergeCommit": {"oid": sha}, "additions": add, "deletions": dele})
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--since", default="2024-10-01")
    args = p.parse_args()
    path = os.path.join(ROOT, "candidates.jsonl")
    known = {json.loads(l)["pr"]: json.loads(l) for l in open(path)} if os.path.exists(path) else {}
    new = 0
    for pr in commits(args.since):
        if pr["number"] in known:
            continue
        c = classify(pr)
        if c:
            c["source"] = "git-history"
            known[pr["number"]] = c
            new += 1
    rows = sorted(known.values(), key=lambda c: c["merged_at"])
    with open(path, "w") as f:
        for c in rows:
            f.write(json.dumps(c) + "\n")
    print(f"{new} new model additions; {len(rows)} candidates total; "
          f"{sum(c['has_modular'] and c['has_tests'] for c in rows)} with modular + tests")


if __name__ == "__main__":
    main()
