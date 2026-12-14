"""Step-1 numbers: what the benchmark contains (per PR and per split).

  python reviewer-agent/bench/stats.py   -> prints tables, writes data/stats.json

anchor_ok: for inline units, the commented code line (last line of the diff hunk) is present in the round's
snapshot patch -- checks that the rebuilt snapshot is what the maintainer looked at.
"""

import collections
import json

from common import DATA, GH_CACHE, dump, load, setfile

COAUTHOR_SHARE = 0.3  # a maintainer who wrote >= 30% of the PR's commits is a co-author: their comments may be self-notes


def coauthors(pr):
    cs = load(f"{GH_CACHE}/{pr}/commits.json")
    n = collections.Counter((c.get("author") or {}).get("login") for c in cs)
    return {w for w, k in n.items() if w and k >= COAUTHOR_SHARE * len(cs)}


def target(u):
    """A benchmark item: a substantive (non-nit) defect a reviewer could find in the code, by a non-co-author."""
    lab = u["lab"]
    return lab["type"] == "defect" and lab["severity"] != "nit" and lab["code_visible"] and not u["coauthor"]


def anchor(u, patch):
    lines = [x for x in (u.get("diff_hunk") or "").splitlines() if not x.startswith("@@")]
    if not lines:
        return None
    last = lines[-1][1:].strip()
    return (len(last) < 4) or (last in patch)


def main():
    prs = load(setfile("prs"))
    rows, allu = [], []
    for x in prs:
        d = f"{DATA}/prs/{x['pr']}"
        meta, us = load(f"{d}/meta.json"), load(f"{d}/comments.json")
        labels = load(f"{d}/labels.json")["labels"]
        patches = {r["k"]: open(f"{d}/{r['dir']}/patch.diff").read() for r in meta["rounds"]}
        co = coauthors(x["pr"])
        for u, l in zip(us, labels):
            assert str(u["id"]) == str(l["id"])
            u.update(lab=l, split=x["split"], pr=x["pr"], coauthor=u["who"] in co)
            u["target"] = target(u)
            if u["kind"] == "inline" and u["round"] is not None:
                u["anchor_ok"] = anchor(u, patches[u["round"]])
        allu += us
        t = collections.Counter(u["lab"]["type"] for u in us)
        sub = [u for u in us if u["lab"]["type"] == "defect"]
        rows.append({"pr": x["pr"], "model": x["model"], "split": x["split"], "era": x["era"][:2],
                     "remote": bool(x["remote_code"]), "additions": x["additions"], "rounds": len(meta["rounds"]),
                     "units": len(us), **{k: t.get(k, 0) for k in ("defect", "nit", "question", "praise", "meta")},
                     "defect_code_visible": sum(u["lab"]["code_visible"] for u in sub),
                     "defect_on_generated": sum(u.get("path_status") == "generated" for u in sub),
                     "target": sum(u["target"] for u in us), "coauthor_units": sum(u["coauthor"] for u in us),
                     "fallback": sum(bool(u.get("commit_fallback")) for u in us),
                     "anchor_ok": f"{sum(u.get('anchor_ok') is True for u in us)}/{sum('anchor_ok' in u and u['anchor_ok'] is not None for u in us)}"})
    hdr = list(rows[0])
    print("\t".join(hdr))
    for r in rows:
        print("\t".join(str(r[k]) for k in hdr))

    def summary(us):
        t = collections.Counter(u["lab"]["type"] for u in us)
        sub = [u for u in us if u["lab"]["type"] == "defect"]
        inl = [u for u in us if "anchor_ok" in u and u["anchor_ok"] is not None]
        return {
            "prs": len({u["pr"] for u in us}), "units": len(us), "types": dict(t.most_common()),
            "target_items": sum(u["target"] for u in us), "coauthor_units": sum(u["coauthor"] for u in us),
            "target_categories": dict(collections.Counter(u["lab"]["category"] for u in us if u["target"]).most_common()),
            "target_per_pr_median": sorted(collections.Counter(u["pr"] for u in us if u["target"]).values())[
                len({u["pr"] for u in us if u["target"]}) // 2],
            "defect_categories": dict(collections.Counter(u["lab"]["category"] for u in sub).most_common()),
            "defect_severity": dict(collections.Counter(u["lab"]["severity"] for u in sub).most_common()),
            "defect_code_visible": round(sum(u["lab"]["code_visible"] for u in sub) / max(1, len(sub)), 3),
            "defect_addressed": dict(collections.Counter(u["lab"]["addressed"] for u in sub)),
            "defect_by_kind": dict(collections.Counter(u["kind"] for u in sub)),
            "defect_path_status": dict(collections.Counter(u.get("path_status") for u in sub)),
            "anchor_ok_rate": round(sum(u["anchor_ok"] for u in inl) / max(1, len(inl)), 3),
            "fallback_units": sum(bool(u.get("commit_fallback")) for u in us),
            "reviewers": dict(collections.Counter(u["who"] for u in sub).most_common(12)),
        }

    splits = sorted({u["split"] for u in allu})
    out = {"rows": rows, "all": summary(allu), **{s: summary([u for u in allu if u["split"] == s]) for s in splits}}
    dump(out, setfile("stats"))
    for k in ("all", *splits):
        print(f"\n== {k} ==")
        for kk, v in out[k].items():
            print(f"{kk}: {v}")
    # per-unit flat file for the later steps (benchmark items = substantive, code-visible defects)
    dump([{k: u.get(k) for k in ("pr", "split", "id", "kind", "who", "round", "path", "line", "path_status",
                                 "commit_fallback", "anchor_ok", "coauthor", "target", "body", "lab")} for u in allu], setfile("units"))


if __name__ == "__main__":
    main()
