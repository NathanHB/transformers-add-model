"""Pick the benchmark PRs from the pool, stratified by era, remote code and size; assign dev/test.

  python reviewer-agent/bench/select_prs.py candidates   -> data/candidates.json (pre-selection to fetch, ~13 per era)
  python reviewer-agent/bench/select_prs.py final        -> data/prs.json (needs the candidates fetched; keeps PRs with
                                                   >= MIN_UNITS maintainer asks, 8-9 per era, ~1/3 test)
Deterministic: no randomness, only sorting.
"""

import sys

from common import DATA, GH_CACHE, MAINTAINERS, dump, load

ERAS = [("E1 2023-06..2024-06", "2023-06", "2024-07"), ("E2 2024-07..2025-06", "2024-07", "2025-07"),
        ("E3 2025-07..2026-02", "2025-07", "2026-03"), ("E4 2026-03..2026-11", "2026-03", "2027")]
PER_ERA_CAND, PER_ERA = 13, 8
MIN_UNITS = 15


def spread(xs, n):
    """n items evenly spaced over xs (sorted by size)."""
    if len(xs) <= n:
        return xs
    return [xs[round(i * (len(xs) - 1) / (n - 1))] for i in range(n)]


def era_of(x):
    return next(name for name, lo, hi in ERAS if lo <= x["merged_at"][:7] < hi)


def candidates():
    pool = load(f"{DATA}/pool.json")
    out = []
    for name, lo, hi in ERAS:
        xs = sorted((x for x in pool if lo <= x["merged_at"][:7] < hi), key=lambda x: x["additions"])
        remote = [x for x in xs if x["remote_code"]]
        nr = min(len(remote), PER_ERA_CAND // 3 + 1)
        pick = spread(remote, nr)
        pick += spread([x for x in xs if x not in pick], PER_ERA_CAND - len(pick))
        out += [dict(x, era=name) for x in pick]
    dump(out, f"{DATA}/candidates.json")
    print(" ".join(str(x["pr"]) for x in out))


def maintainer_units(pr):
    g = f"{GH_CACHE}/{pr}"
    author = load(f"{g}/pull.json")["user"]["login"]
    m = MAINTAINERS - {author}
    roots = [c for c in load(f"{g}/review_comments.json") if c["user"]["login"] in m and not c.get("in_reply_to_id")]
    return len(roots)


def final():
    cands = load(f"{DATA}/candidates.json")
    chosen = []
    for name, _, _ in ERAS:
        xs = [dict(x, maintainer_roots=maintainer_units(x["pr"])) for x in cands if x["era"] == name]
        ok = sorted([x for x in xs if x["maintainer_roots"] >= MIN_UNITS], key=lambda x: x["additions"])
        remote = [x for x in ok if x["remote_code"]][:3]
        rest = spread([x for x in ok if x not in remote], PER_ERA - len(remote))
        era = sorted(remote + rest, key=lambda x: x["merged_at"])
        for i, x in enumerate(era):
            x["split"] = "test" if i % 3 == 1 else "dev"
        chosen += era
    dump(chosen, f"{DATA}/prs.json")
    for x in chosen:
        print(x["split"], x["era"][:2], x["pr"], x["model"], x["merged_at"][:7], x["additions"],
              "remote" if x["remote_code"] else "-", x["maintainer_roots"])
    print(len(chosen), "PRs;", sum(x["split"] == "test" for x in chosen), "test")


if __name__ == "__main__":
    {"candidates": candidates, "final": final}[sys.argv[1]]()
