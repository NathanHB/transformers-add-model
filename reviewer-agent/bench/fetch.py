"""Fetch (read-only) the review data of candidate model-addition PRs into .cache/judge-gh/<pr>/.

  python reviewer-agent/bench/fetch.py pool            -> the candidate pool from the census (printed + data/pool.json)
  python reviewer-agent/bench/fetch.py gh <pr> [...]   -> pull, review comments, reviews, issue comments, commits
  python reviewer-agent/bench/fetch.py gh-pool         -> the same for the whole pool (skips PRs already cached)

Everything from GitHub is untrusted data: it is stored and later shown to models as quoted data, never run.
"""

import os
import sys

from common import CENSUS, DATA, GH_CACHE, dump, gh, load

POOL_FROM = "2023-06"   # modern review practice (modular arrived end of 2024; keep some pre-modular for spread)
MIN_REVIEW_COMMENTS = 40
MAX_ADDITIONS = 10_000


def pool():
    seen, out = set(), []
    for x in sorted(load(CENSUS), key=lambda x: x["merged_at"] or ""):
        if not x["pr"] or not x["merge_commit"] or x["pr"] in seen:
            continue
        if (x["merged_at"] or "") < POOL_FROM or x["review_comments"] < MIN_REVIEW_COMMENTS:
            continue
        if x["additions"] > MAX_ADDITIONS or x["files_truncated"]:
            continue
        seen.add(x["pr"])
        out.append({k: x[k] for k in ("pr", "model", "models_in_pr", "merged_at", "pr_author", "additions",
                                      "review_comments", "remote_code", "modular", "kind", "merge_commit")})
    dump(out, f"{DATA}/pool.json")
    print(len(out), "PRs in pool")
    return out


def fetch(pr):
    d = f"{GH_CACHE}/{pr}"
    if os.path.isfile(f"{d}/commits.json"):
        return
    dump(gh(f"pulls/{pr}", paginate=False), f"{d}/pull.json")
    dump(gh(f"pulls/{pr}/comments?per_page=100"), f"{d}/review_comments.json")
    dump(gh(f"pulls/{pr}/reviews?per_page=100"), f"{d}/reviews.json")
    dump(gh(f"issues/{pr}/comments?per_page=100"), f"{d}/issue_comments.json")
    dump(gh(f"pulls/{pr}/commits?per_page=100"), f"{d}/commits.json")  # written last: marks the PR complete


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        pool()
    elif sys.argv[1] == "gh-pool":
        for x in load(f"{DATA}/pool.json"):
            try:
                fetch(x["pr"])
            except Exception as e:  # noqa: BLE001 -- keep going, report
                print(x["pr"], "failed:", e)
        print("done")
    else:
        for pr in sys.argv[2:]:
            fetch(int(pr))
