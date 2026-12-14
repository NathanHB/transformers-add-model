"""The "mic" PR set: the merged PRs of the 27 MIC v1 tasks, for calibrating a review judge on them.

  python reviewer-agent/bench/mic_set.py   -> data/prs_mic.json (split "mic"), from models/<m>.json and the gh cache

Then, with JUDGE_SET=mic: bench/label.py <prs>, bench/stats.py, run_judge.py plan/run, match.py, eval.py (each
uses data/<name>_mic.json; the benchmark's own prs/units/plan files are not touched).
"""

import json
import os
import sys

from common import DATA, GH_CACHE, ROOT, dump, load

sys.path.insert(0, os.path.join(ROOT, "mic", "lean"))
from offline_eval import V1  # noqa: E402


def era(merged_at):
    return "E1" if merged_at < "2024-06" else "E2" if merged_at < "2025-06" else "E3"


def main():
    out = []
    for m in V1:
        pr = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))["pr"]
        pull = load(f"{GH_CACHE}/{pr}/pull.json")
        out.append({"pr": pr, "model": m, "merged_at": pull["merged_at"], "pr_author": pull["user"]["login"],
                    "additions": pull["additions"], "review_comments": pull.get("review_comments"),
                    "remote_code": None, "merge_commit": pull["merge_commit_sha"], "era": era(pull["merged_at"]),
                    "split": "mic"})
    dump(out, f"{DATA}/prs_mic.json")
    print(len(out), "PRs ->", f"{DATA}/prs_mic.json")


if __name__ == "__main__":
    main()
