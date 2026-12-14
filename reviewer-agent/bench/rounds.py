"""Rebuild what each maintainer review round looked at, and the maintainers' comments on it.

  python reviewer-agent/bench/rounds.py <pr> [...]   -> reviewer-agent/data/prs/<pr>/{meta.json, comments.json, merged.patch,
                                               rounds/<k>_<sha8>/patch.diff}

A comment unit is one maintainer ask: a root inline comment by a maintainer (maintainer replies in the same
thread are folded into it as follow-ups; author replies are kept as context), a maintainer reply that opens
the discussion in an author-started thread, a non-empty maintainer review body, or a maintainer issue comment.
A round is the commit a maintainer reviewed (`original_commit_id` of inline comments, `commit_id` of reviews;
issue comments go to the PR head at the time). Its snapshot is `git diff merge-base(commit, main)..commit`
filtered to what a reviewer of the modern pipeline reads (no generated files, conversion scripts or utils/),
the same filter as review/calibrate_review.py.
"""

import bisect
import os
import re
import subprocess
import sys

from common import DATA, GH_CACHE, MAINTAINERS, dump, git, has_commit, load

BOT_PREFIX = re.compile(r"^\s*(run-slow|\[For maintainers\]|@bot|/run|cc @)", re.I)


def generated(sha, path):
    try:
        return "automatically generated from" in git("show", f"{sha}:{path}")[:600]
    except subprocess.CalledProcessError:
        return False


def snapshot(base, head):
    files = git("diff", "--name-only", base, head).split()
    gen = [f for f in files if f.endswith(".py") and generated(head, f)]
    keep = [f for f in files if f not in gen and not re.search(r"/convert_[^/]*\.py$", f) and not f.startswith("utils/")]
    patch = git("diff", base, head, "--", *keep) if keep else ""
    return patch, keep, gen


def ensure(shas):
    missing = [s for s in dict.fromkeys(shas) if s and not has_commit(s)]
    for i in range(0, len(missing), 20):
        git("fetch", "-q", "--filter=blob:none", "origin", *missing[i:i + 20], check=False)
    return [s for s in dict.fromkeys(shas) if s and has_commit(s)]


def units(pr):
    g = f"{GH_CACHE}/{pr}"
    pull = load(f"{g}/pull.json")
    author = pull["user"]["login"]
    maint = MAINTAINERS - {author}
    rc = load(f"{g}/review_comments.json")
    by_id = {c["id"]: c for c in rc}

    def root_of(c):
        while c.get("in_reply_to_id") and c["in_reply_to_id"] in by_id:
            c = by_id[c["in_reply_to_id"]]
        return c

    threads = {}
    for c in sorted(rc, key=lambda c: c["created_at"]):
        threads.setdefault(root_of(c)["id"], []).append(c)

    out = []
    for root_id, cs in threads.items():
        lead = next((c for c in cs if c["user"]["login"] in maint), None)
        if lead is None:
            continue
        rest = [c for c in cs if c is not lead and c["created_at"] >= lead["created_at"]]
        out.append({
            "kind": "inline", "id": lead["id"], "who": lead["user"]["login"], "created_at": lead["created_at"],
            "commit": lead["original_commit_id"], "path": lead["path"], "line": lead.get("original_line"),
            "start_line": lead.get("original_start_line"), "side": lead.get("side"),
            "diff_hunk": "\n".join(lead["diff_hunk"].splitlines()[-12:]), "body": lead["body"],
            "outdated": lead.get("position") is None,  # the line changed after the comment: a (weak) "addressed" signal
            "thread": [{"who": c["user"]["login"], "role": "maintainer" if c["user"]["login"] in maint else
                        ("author" if c["user"]["login"] == author else "other"), "body": c["body"][:800]} for c in rest],
            "context_before": [{"who": c["user"]["login"], "body": c["body"][:800]} for c in cs
                               if c["created_at"] < lead["created_at"]],
        })
    for r in load(f"{g}/reviews.json"):
        if r["user"] and r["user"]["login"] in maint and (r.get("body") or "").strip() and r.get("submitted_at"):
            out.append({"kind": "review", "id": r["id"], "who": r["user"]["login"], "created_at": r["submitted_at"],
                        "commit": r["commit_id"], "path": None, "line": None, "body": r["body"], "state": r["state"]})
    commits = sorted((c["commit"]["committer"]["date"], c["sha"]) for c in load(f"{g}/commits.json"))
    dates = [d for d, _ in commits]
    for c in load(f"{g}/issue_comments.json"):
        if c["user"]["login"] in maint and not BOT_PREFIX.match(c["body"] or ""):
            i = bisect.bisect_right(dates, c["created_at"]) - 1
            out.append({"kind": "issue", "id": c["id"], "who": c["user"]["login"], "created_at": c["created_at"],
                        "commit": commits[i][1] if i >= 0 else None, "path": None, "line": None, "body": c["body"]})
    return pull, author, sorted(out, key=lambda u: u["created_at"])


def build(pr):
    pull, author, us = units(pr)
    merge = pull["merge_commit_sha"]
    shas = ensure([u["commit"] for u in us] + [merge, pull["head"]["sha"]])
    have = set(shas)
    main = git("rev-parse", "origin/main").strip()
    d = f"{DATA}/prs/{pr}"
    parent = git("rev-parse", f"{merge}^").strip()
    merged_patch, merged_files, merged_gen = snapshot(parent, merge)
    os.makedirs(d, exist_ok=True)
    open(f"{d}/merged.patch", "w").write(merged_patch)

    # Reviewed commits GitHub no longer serves (force-pushed away): use the PR commit with the latest author
    # date before the comment (rebases keep author dates), flagged commit_fallback.
    pcs = sorted((c["commit"]["author"]["date"], c["sha"]) for c in load(f"{GH_CACHE}/{pr}/commits.json"))
    for u in us:
        if u["commit"] not in have:
            prior = [s for t, s in pcs if t <= u["created_at"]]
            while prior and not (prior[-1] in have or has_commit(prior[-1])):
                prior.pop()
            if prior:
                have.add(prior[-1])
                u["original_commit"], u["commit"], u["commit_fallback"] = u["commit"], prior[-1], True
    # rounds: distinct reviewed commits, in order of the first maintainer comment on them
    order = []
    for u in us:
        if u["commit"] in have and u["commit"] not in order:
            order.append(u["commit"])
    rounds = []
    for k, sha in enumerate(order):
        base = git("merge-base", sha, main).strip()
        patch, files, gen = snapshot(base, sha)
        rd = f"{d}/rounds/{k:02d}_{sha[:8]}"
        os.makedirs(rd, exist_ok=True)
        open(f"{rd}/patch.diff", "w").write(patch)  # full; the judge truncates to its own budget
        rounds.append({"k": k, "sha": sha, "base": base, "dir": os.path.relpath(rd, d), "patch_bytes": len(patch),
                       "files": files, "generated": gen})
    rk = {r["sha"]: r for r in rounds}
    for u in us:
        r = rk.get(u["commit"])
        u["round"] = r["k"] if r else None
        if u["path"]:
            u["path_status"] = ("in_patch" if r and u["path"] in r["files"] else
                                "generated" if r and u["path"] in r["generated"] else "other")
    meta = {"pr": pr, "title": pull["title"], "author": author, "merge": merge, "parent": parent,
            "created_at": pull["created_at"], "merged_at": pull["merged_at"], "rounds": rounds,
            "merged_files": merged_files, "merged_generated": merged_gen, "merged_patch_bytes": len(merged_patch),
            "units": len(us), "units_by_kind": {k: sum(u["kind"] == k for u in us) for k in ("inline", "review", "issue")},
            "missing_commits": sorted({u["commit"] for u in us if u["commit"] and u["commit"] not in have}),
            "fallback_units": sum(bool(u.get("commit_fallback")) for u in us)}
    dump(meta, f"{d}/meta.json")
    dump(us, f"{d}/comments.json")
    print(f"{pr}: {len(us)} units {meta['units_by_kind']}, {len(rounds)} rounds, "
          f"missing {len(meta['missing_commits'])}, merged {len(merged_patch) // 1000}KB")


if __name__ == "__main__":
    for pr in sys.argv[1:]:
        build(int(pr))
