"""Calibrate the review score on real PRs: the diff a maintainer first reviewed ("draft") vs the merged diff.

  python calibrate_review.py prep <out_dir> <pr> [<pr> ...]   -> <out_dir>/<pr>/{meta.json, draft.patch, merged.patch}
  python calibrate_review.py report <out_dir> [tag]             -> metrics over <out_dir>/<pr>/<tag>_{draft,merged}.json

prep reads the PR through `gh api` and the git objects from the local transformers clone (read-only GitHub
use). The patches keep what a reviewer reads: modular files, hand-written model files, shared code, docs
and tests; generated files (modular banner) and conversion scripts are dropped.
A good judge scores merged above draft, and its draft score falls as the PR's review load grows.
"""

import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIT = os.environ.get("TRANSFORMERS_REPO", os.path.join(ROOT, ".cache", "transformers"))
REPO = "huggingface/transformers"
MAINTAINERS = {"ArthurZucker", "vasqu", "molbap", "Cyrilvallez", "zucchini-nlp", "qubvel", "hmellor", "3outeille",
               "remi-or", "ebezzam", "eustlb", "yonigozlan", "stevhliu", "Rocketknight1", "SunMarc", "ydshieh",
               "itazap", "LysandreJik", "gante", "IlyasMoutawwakil", "MekkCyber", "manueldeprada", "zRzRzRzRzRzRzR"}
MAX_PATCH = 150_000


def gh(path):
    out = subprocess.run(["gh", "api", "--paginate", f"repos/{REPO}/{path}"], capture_output=True, text=True, check=True)
    return json.loads(re.sub(r"\]\s*\[", ",", out.stdout))  # --paginate concatenates JSON arrays


def git(*args):
    return subprocess.run(["git", "-C", GIT, *args], capture_output=True, text=True, check=True).stdout


def generated(sha, path):
    try:
        head = git("show", f"{sha}:{path}")[:600]
    except subprocess.CalledProcessError:
        return False
    return "automatically generated from" in head


def review_patch(base, head):
    files = git("diff", "--name-only", base, head).split()
    keep = [f for f in files if not re.search(r"/convert_[^/]*\.py$", f) and not f.startswith("utils/")
            and not generated(head, f)]
    patch = git("diff", base, head, "--", *keep) if keep else ""
    if len(patch) > MAX_PATCH:
        patch = patch[:MAX_PATCH] + "\n[... truncated ...]\n"
    return patch, keep


def prep(out, pr):
    d = os.path.join(out, str(pr))
    os.makedirs(d, exist_ok=True)
    info = gh(f"pulls/{pr}")
    author = info["user"]["login"]
    comments = [c for c in gh(f"pulls/{pr}/comments") if c["user"]["login"] in MAINTAINERS - {author}]
    reviews = [r for r in gh(f"pulls/{pr}/reviews") if r["user"]["login"] in MAINTAINERS - {author}]
    firsts = sorted([(c["created_at"], c["original_commit_id"]) for c in comments]
                    + [(r["submitted_at"], r["commit_id"]) for r in reviews if r.get("submitted_at")])
    merge = info["merge_commit_sha"]
    git("fetch", "-q", "origin", f"pull/{pr}/head", merge)
    parent = git("rev-parse", f"{merge}^").strip()
    draft = firsts[0][1] if firsts else None
    if draft:
        try:
            git("cat-file", "-e", f"{draft}^{{commit}}")
        except subprocess.CalledProcessError:
            git("fetch", "-q", "origin", draft)
    meta = {"pr": pr, "title": info["title"], "author": author, "merge": merge, "parent": parent, "draft": draft,
            "maintainer_inline_comments": len(comments),
            "maintainer_reviews": len(reviews),
            "comments_by": sorted({c["user"]["login"] for c in comments})}
    merged_patch, merged_files = review_patch(parent, merge)
    open(f"{d}/merged.patch", "w").write(merged_patch)
    if draft:
        base = git("merge-base", draft, merge).strip()
        draft_patch, draft_files = review_patch(base, draft)
        open(f"{d}/draft.patch", "w").write(draft_patch)
        meta.update(draft_base=base, draft_files=draft_files, same_as_merged=draft_patch == merged_patch)
    meta["merged_files"] = merged_files
    # The new model: a modular file in a package that also gets a new tests/models/<m>/ directory (PRs also
    # edit other models' modular files).
    new = {f.split("/")[2] for f in merged_files if re.match(r"tests/models/[^/]+/__init__\.py$", f)}
    mods = [x.group(1) for x in (re.match(r"src/transformers/models/([^/]+)/modular_\1\.py$", f) for f in merged_files) if x]
    meta["model"] = next((x for x in mods if x in new), mods[0] if mods else None)
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    # The maintainers' comments, kept for recall analysis (which judge items they correspond to).
    json.dump([{"who": c["user"]["login"], "path": c["path"], "body": c["body"][:600]} for c in comments],
              open(f"{d}/comments.json", "w"), indent=1)
    print(f"{pr}: draft {str(draft)[:8]} ({len(comments)} maintainer comments), "
          f"patches {os.path.getsize(f'{d}/draft.patch') if draft else 0 // 1} / {len(merged_patch)} bytes")


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx, sy = sum((a - mx) ** 2 for a in rx) ** 0.5, sum((b - my) ** 2 for b in ry) ** 0.5
    return round(cov / (sx * sy), 3) if sx and sy else None


def report(out, tag="judge"):
    """Metrics over <out>/<pr>/<tag>_{draft,merged}.json (judge answers in the review_judge.py format)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from review_judge import load

    rows = []
    for pr in sorted(os.listdir(out)):
        d = os.path.join(out, pr)
        if not os.path.isfile(f"{d}/meta.json"):
            continue
        meta = json.load(open(f"{d}/meta.json"))
        row = {"pr": int(pr), "model": meta.get("model"), "comments": meta["maintainer_inline_comments"]}
        for v in ("draft", "merged"):
            if os.path.isfile(f"{d}/{tag}_{v}.json"):
                row[v] = load(f"{d}/{tag}_{v}.json")
        rows.append(row)
    both = [r for r in rows if "draft" in r and "merged" in r]
    wins = sum(r["merged"]["review_load"] < r["draft"]["review_load"] for r in both)
    ties = sum(r["merged"]["review_load"] == r["draft"]["review_load"] for r in both)
    items = {}
    for r in both:
        for v in ("draft", "merged"):
            for k, w in r[v]["by_item"].items():
                items.setdefault(k, {"draft": 0, "merged": 0})[v] += w
    result = {
        "prs": rows,
        "merged_less_load": f"{wins}/{len(both)} (ties {ties})",
        "mean_load": {v: round(sum(r[v]["review_load"] for r in both) / len(both), 1) for v in ("draft", "merged")} if both else None,
        "spearman_draft_load_vs_comments": spearman([r["draft"]["review_load"] for r in both],
                                                    [r["comments"] for r in both]) if len(both) > 2 else None,
        "spearman_draft_rounds_vs_comments": spearman([float(r["draft"]["rounds_estimate"] or 0) for r in both],
                                                      [r["comments"] for r in both]) if len(both) > 2 else None,
        "load_by_item": dict(sorted(items.items(), key=lambda kv: kv[1]["merged"] - kv[1]["draft"])),
    }
    json.dump(result, open(os.path.join(out, f"report_{tag}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items() if k not in ("prs", "load_by_item")}, indent=1))
    for r in rows:
        print(r["pr"], r["model"], r["comments"], {v: (r[v]["review_load"], r[v]["by_severity"], r[v]["rounds_estimate"])
                                                   for v in ("draft", "merged") if v in r})


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        for pr in sys.argv[3:]:
            prep(sys.argv[2], int(pr))
    else:
        report(sys.argv[2], *sys.argv[3:4])
