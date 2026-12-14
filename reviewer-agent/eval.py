"""Benchmark metrics for one or more judges, on dev and test.

  python reviewer-agent/eval.py kimi [claude ...] [--split dev|test|all]   -> prints, writes data/eval_<judge>.json

recall        share of benchmark items (substantive, code-visible maintainer defects on the judged round) that
              the judge raised: strict = a `same` pair, lenient = same or related. Micro (pooled) and macro
              (mean over PRs, so esmc's 67 items don't dominate). `in_view` restricts to items whose file
              was in the (possibly cut) patch the judge saw.
precision~    share of the judge's issues on reviewed rounds that match any maintainer defect/nit raised on
              that round or later (a lower bound on precision: maintainers miss things too).
merged        what the judge still flags on the merged diff (accepted code): issues, load, blocking count.
ranking       merged load < first-round load (wins/ties), and Spearman of the first-round load with the PR's
              review load (number of benchmark items over all rounds).
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
from common import DATA, ROOT, SET, dump, load, setfile  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "reviewer-agent"))
from calibrate_review import spearman  # noqa: E402

WEIGHTS = {"blocking": 4, "major": 2, "nit": 0.5}


def jload(issues):
    return sum(WEIGHTS.get(str(i.get("severity")).lower(), 0) for i in issues)


def evaluate(judge, split, matcher="llm"):
    units = load(setfile("units"))
    plan = [p for p in load(setfile("plan")) if split == "all" or p["split"] == split]
    R = collections.Counter()
    per_pr, cat, sev, prec, merged, rank = [], collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0]), [0, 0], [], []
    missing = []
    for p in plan:
        d = f"{DATA}/runs/{judge}/{p['pr']}"
        hit_pr, n_pr = 0, 0
        loads = {}
        for v in p["versions"]:
            f = f"{d}/{v['version']}.json"
            if not os.path.isfile(f):
                missing.append((p["pr"], v["version"]))
                continue
            ans = load(f)
            issues = ans.get("issues", [])
            loads[v["version"]] = jload(issues)
            if v["round"] is None:
                merged.append({"pr": p["pr"], "issues": len(issues), "load": jload(issues),
                               "blocking": sum(str(i.get("severity")).lower() == "blocking" for i in issues)})
                continue
            mf = f"{d}/{v['version']}.{'match' if matcher == 'llm' else 'hmatch'}.json"
            if not os.path.isfile(mf):
                missing.append((p["pr"], v["version"] + ".match"))
                continue
            m = load(mf)
            same = {str(x["unit"]) for x in m["pairs"] if x["strength"] == "same"}
            rel = {str(x["unit"]) for x in m["pairs"]}
            view = set(ans.get("_run", {}).get("files_in_view", []))
            tg = [u for u in units if u["pr"] == p["pr"] and u["target"] and u["round"] == v["round"]]
            for u in tg:
                s, l = str(u["id"]) in same, str(u["id"]) in rel
                R["items"] += 1
                R["strict"] += s
                R["lenient"] += l
                if not u["path"] or u["path"] in view:
                    R["in_view"] += 1
                    R["in_view_strict"] += s
                cat[u["lab"]["category"]][0] += s
                cat[u["lab"]["category"]][1] += 1
                sev[u["lab"]["severity"]][0] += s
                sev[u["lab"]["severity"]][1] += 1
                hit_pr += s
                n_pr += 1
            matched_issues = {x["issue"] for x in m["pairs"]}
            prec[0] += len(matched_issues)
            prec[1] += len(issues)
            R["issues_reviewed"] += len(issues)
            R["runs_reviewed"] += 1
        if n_pr:
            per_pr.append(hit_pr / n_pr)
        if "first" in loads and "merged" in loads:
            rank.append((loads["first"], loads["merged"], p["targets_total"]))
    out = {
        "judge": judge, "split": split, "prs": len(plan), "missing": missing,
        "recall_strict_micro": round(R["strict"] / max(1, R["items"]), 3),
        "recall_lenient_micro": round(R["lenient"] / max(1, R["items"]), 3),
        "recall_strict_macro": round(sum(per_pr) / max(1, len(per_pr)), 3),
        "recall_strict_in_view": round(R["in_view_strict"] / max(1, R["in_view"]), 3),
        "items": R["items"], "items_in_view": R["in_view"],
        "issues_per_reviewed_run": round(R["issues_reviewed"] / max(1, R["runs_reviewed"]), 1),
        "precision_proxy": round(prec[0] / max(1, prec[1]), 3),
        "merged_issues_mean": round(sum(m["issues"] for m in merged) / max(1, len(merged)), 1),
        "merged_load_mean": round(sum(m["load"] for m in merged) / max(1, len(merged)), 1),
        "merged_blocking_total": sum(m["blocking"] for m in merged),
        "merged_with_blocking": f"{sum(m['blocking'] > 0 for m in merged)}/{len(merged)}",
        "first_load_mean": round(sum(r[0] for r in rank) / max(1, len(rank)), 1),
        "merged_less_load": f"{sum(r[1] < r[0] for r in rank)}/{len(rank)} (ties {sum(r[1] == r[0] for r in rank)})",
        "spearman_first_load_vs_review_load": spearman([r[0] for r in rank], [r[2] for r in rank]) if len(rank) > 2 else None,
        "recall_by_category": {k: f"{a}/{b}" for k, (a, b) in sorted(cat.items(), key=lambda kv: -kv[1][1])},
        "recall_by_severity": {k: f"{a}/{b}" for k, (a, b) in sev.items()},
    }
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("judges", nargs="+")
    a.add_argument("--split", default=None)
    a.add_argument("--matcher", default="llm", choices=["llm", "heur"])
    a = a.parse_args()
    for j in a.judges:
        res = {s: evaluate(j, s, a.matcher) for s in ([a.split] if a.split else (["all"] if SET else ["dev", "test", "all"]))}
        dump(res, f"{DATA}/eval_{j}{'_' + SET if SET else ''}{'' if a.matcher == 'llm' else '_heur'}.json")
        for s, r in res.items():
            print(f"\n== {j} / {s} ==")
            for k, v in r.items():
                if k not in ("judge", "split"):
                    print(f"{k}: {v}")
