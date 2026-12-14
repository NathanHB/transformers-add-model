"""Free, deterministic matcher (no LLM): judge issue <-> maintainer comment by file, line proximity and word overlap.

  python reviewer-agent/match_heur.py <judge>                -> data/runs/<judge>/<pr>/<version>.hmatch.json
  python reviewer-agent/match_heur.py calibrate <judge>      -> agreement with the LLM matcher's `same` pairs on <judge>

A pair is `same` when the issue cites the comment's file and a line within LINE_WINDOW of it, and the
issue text shares enough content words with the comment (ask + body); a comment without a location (review body)
needs a higher word overlap with any issue. It is coarser than the LLM matcher; it is calibrated on the
baseline runs (where both exist) and used to compare variants with the same yardstick.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
from common import DATA, dump, load  # noqa: E402

LINE_WINDOW = 40          # tuned on baseline dev runs against the LLM matcher (F1 0.60)
MIN_OVERLAP = 0.18        # shared / smaller set of content words, located comments
MIN_OVERLAP_GLOBAL = 0.45  # comments without a location
STOP = set("""the a an to of in and or is are be this that it for on with as by we not no can should use used using
instead here there just only also from into than then so if do does done let lets let's need needs make
would could maybe please like same one all any more other its it's at have has which what when why how
""".split())


def words(text):
    return {w for w in re.findall(r"[a-z_][a-z0-9_]{2,}", (text or "").lower()) if w not in STOP}


def cited(where):
    """(basename, [line ranges]) pairs cited in an issue's `where`."""
    out = []
    for m in re.finditer(r"([\w./-]+\.(?:py|md|yml|json))(?::(\d+)(?:\s*-\s*(\d+))?)?", where or ""):
        a = int(m.group(2)) if m.group(2) else None
        b = int(m.group(3)) if m.group(3) else a
        out.append((os.path.basename(m.group(1)), a, b))
    # extra bare line numbers after the first file (":122, :158", ", 1478-1482")
    if out:
        for m in re.finditer(r"(?:,|and)\s*:?(\d+)(?:\s*-\s*(\d+))?", where or ""):
            a = int(m.group(1))
            out.append((out[0][0], a, int(m.group(2)) if m.group(2) else a))
    return out


def overlap(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def pairs_for(units, issues):
    out = []
    for u in units:
        uw = words((u["lab"]["ask"] or "") + " " + (u["body"] or ""))
        for i, x in enumerate(issues):
            iw = words(f"{x.get('what')} {x.get('instead')} {x.get('item')}")
            ov = overlap(uw, iw)
            if u["path"]:
                base = os.path.basename(u["path"])
                locs = [c for c in cited(x.get("where")) if c[0] == base]
                if not locs:
                    continue
                near = u["line"] is None or any(a is None or a - LINE_WINDOW <= u["line"] <= b + LINE_WINDOW for _, a, b in locs)
                if near and ov >= MIN_OVERLAP:
                    out.append({"unit": str(u["id"]), "issue": i, "strength": "same", "overlap": round(ov, 2)})
            elif ov >= MIN_OVERLAP_GLOBAL:
                out.append({"unit": str(u["id"]), "issue": i, "strength": "same", "overlap": round(ov, 2)})
    return out


def run(judge):
    units = load(f"{DATA}/units.json")
    n = 0
    for p in load(f"{DATA}/plan.json"):
        for v in p["versions"]:
            f = f"{DATA}/runs/{judge}/{p['pr']}/{v['version']}.json"
            if v["round"] is None or not os.path.isfile(f):
                continue
            cands = [u for u in units if u["pr"] == p["pr"] and u["round"] is not None and u["round"] >= v["round"]
                     and u["lab"]["type"] in ("defect", "nit") and not u["coauthor"]]
            issues = load(f).get("issues", [])
            dump({"matcher": "heuristic", "round": v["round"], "n_issues": len(issues),
                  "candidates": [str(u["id"]) for u in cands], "pairs": pairs_for(cands, issues)},
                 f.replace(".json", ".hmatch.json"))
            n += 1
    print(f"{judge}: {n} runs matched heuristically")


def calibrate(judge):
    """Item-level agreement on benchmark items: heuristic `same` vs LLM `same`."""
    units = {(u["pr"], str(u["id"])): u for u in load(f"{DATA}/units.json")}
    tp = fp = fn = tn = 0
    for p in load(f"{DATA}/plan.json"):
        for v in p["versions"]:
            base = f"{DATA}/runs/{judge}/{p['pr']}/{v['version']}"
            if v["round"] is None or not os.path.isfile(base + ".match.json") or not os.path.isfile(base + ".hmatch.json"):
                continue
            llm = {x["unit"] for x in load(base + ".match.json")["pairs"] if x["strength"] == "same"}
            heu = {x["unit"] for x in load(base + ".hmatch.json")["pairs"]}
            for (pr, uid), u in units.items():
                if pr == p["pr"] and u["target"] and u["round"] == v["round"]:
                    a, b = uid in heu, uid in llm
                    tp += a and b
                    fp += a and not b
                    fn += b and not a
                    tn += not a and not b
    n = tp + fp + fn + tn
    print(json.dumps({"items": n, "llm_recall": round((tp + fn) / n, 3), "heuristic_recall": round((tp + fp) / n, 3),
                      "agreement": round((tp + tn) / n, 3), "heuristic_precision_vs_llm": round(tp / max(1, tp + fp), 3),
                      "heuristic_recall_vs_llm": round(tp / max(1, tp + fn), 3)}))


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[2])
    else:
        run(sys.argv[1])
