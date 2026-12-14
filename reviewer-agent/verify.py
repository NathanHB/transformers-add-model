"""Verification pass: a second Kimi call checks each issue of a judge run against the repository snapshot.

  python reviewer-agent/verify.py <src_judge> [--split dev] [--workers 6] [--prs ...]  -> data/runs/<src_judge>_ver/<pr>/<v>.json

The verifier gets the diff, the issue list and the same read-only snapshot (reviewed commit). For each issue it
answers confirmed / wrong / unsure with a severity it can defend. Wrong issues are dropped, unsure ones
become nits, confirmed ones keep the verifier's severity (blocking only if confirmed). Runs through
review/kimi_judge.py (any JSON object is accepted; issues are mapped back here).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
from common import DATA, GIT, ROOT, dump, load  # noqa: E402

SNAP = os.path.join(ROOT, ".cache", "judge-snap")

PROMPT = """You verify an automated code review of a pull request that adds the model `{model}` to
huggingface/transformers. The review below lists issues. Many automated reviews contain false claims, so
check every issue yourself against the repository at the reviewed commit (read-only, at `{repo}`; it
contains this PR's files including the files generated from the modular file: {generated}, and every
existing model). Open the cited lines, the generated file and the parent classes.

How modular files work: defining `<Model>Foo` in modular_<model>.py replaces the parent's `<Parent>Foo`
everywhere inherited code uses it; `del self.attr` / `attr = AttributeError()` remove inherited attributes;
`Parent.__init__(config)` and `def forward(**super_kwargs)` are converter idioms. The generated file is the
truth for what the model does.

For each issue answer:
- `confirmed`: the problem is really there (you saw it), and a transformers maintainer would plausibly ask
  for the change;
- `wrong`: the claim is false (the code does not do that, the parent does not exist or differs, the generated
  file is fine, the convention does not exist in this repository), or the ask contradicts the repository's
  conventions;
- `unsure`: you could not check it.
Give the severity you can defend: `blocking` only if you confirmed the model would not load/run as
released, a public API/shared code is broken, or a large block re-implements an existing one; `major` for a
change a maintainer would request; `nit` for polish.

## Issues
{issues}

## Diff
```diff
{patch}
```

Reply with JSON only: {{"verdicts": [{{"i": <issue number>, "verdict": "confirmed | wrong | unsure", "severity": "blocking | major | nit", "why": "one sentence, cite path:line"}}]}}
"""


def job(src, p, v):
    out_dir = f"{DATA}/runs/{src}_ver/{p['pr']}"
    out = f"{out_dir}/{v['version']}.json"
    src_file = f"{DATA}/runs/{src}/{p['pr']}/{v['version']}.json"
    if os.path.isfile(out) or not os.path.isfile(src_file):
        return "skip"
    os.makedirs(out_dir, exist_ok=True)
    ans = load(src_file)
    issues = ans.get("issues", [])
    meta = load(f"{DATA}/prs/{p['pr']}/meta.json")
    gen = meta["merged_generated"] if v["round"] is None else meta["rounds"][v["round"]]["generated"]
    if not issues:
        dump(dict(ans, _verify={"verdicts": []}), out)
        return "0 issues"
    snap = tempfile.mkdtemp(prefix=f"ver_{p['pr']}_{v['version']}_", dir=SNAP)
    t0 = time.time()
    try:
        subprocess.run(f"git -C {GIT} archive {ans['_run']['tree']} | tar -x -C {snap}", shell=True, check=True)
        listing = "\n".join(f"[{i}] ({x.get('severity')}, {x.get('item')}) {x.get('where')}\n    {x.get('what')}"
                            + (f"\n    instead: {x.get('instead')}" if x.get("instead") else "") for i, x in enumerate(issues))
        prompt = PROMPT.format(model=p["model"], repo=snap, generated=", ".join(gen) or "(none)", issues=listing,
                               patch=open(f"{DATA}/runs/{src}/{p['pr']}/{v['version']}.patch").read())
        pf = f"{out_dir}/{v['version']}.prompt.md"
        open(pf, "w").write(prompt)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "reviewer-agent", "kimi_judge.py"), pf, snap, f"{out}.tmp",
                            "--sessions", f"{DATA}/runs/{src}_ver/_sessions/{p['pr']}_{v['version']}"],
                           capture_output=True, text=True)
        if r.returncode or not os.path.isfile(f"{out}.tmp"):
            open(f"{out_dir}/{v['version']}.err", "w").write(r.stdout[-4000:] + r.stderr[-4000:])
            return f"failed ({r.returncode})"
        verdicts = {int(x["i"]): x for x in load(f"{out}.tmp").get("verdicts", []) if str(x.get("i", "")).isdigit()}
        kept = []
        for i, x in enumerate(issues):
            vd = verdicts.get(i, {"verdict": "unsure"})
            if vd["verdict"] == "wrong":
                continue
            sev = "nit" if vd["verdict"] == "unsure" else vd.get("severity", x.get("severity"))
            kept.append(dict(x, severity=sev, verdict=vd["verdict"], orig_index=i))
        dump(dict(ans, issues=kept, _verify={"verdicts": list(verdicts.values()), "seconds": round(time.time() - t0)}), out)
        os.remove(f"{out}.tmp")
        return f"{len(issues)} -> {len(kept)} issues"
    finally:
        shutil.rmtree(snap, ignore_errors=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("src")
    a.add_argument("--split", default="dev")
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--prs", nargs="*", type=int)
    a = a.parse_args()
    jobs = [(p, v) for p in load(f"{DATA}/plan.json") if (a.split == "all" or p["split"] == a.split)
            and (not a.prs or p["pr"] in a.prs) for v in p["versions"]]

    def go(pv):
        try:
            msg = job(a.src, *pv)
        except Exception as e:  # noqa: BLE001
            msg = f"error: {e}"
        print(pv[0]["pr"], pv[1]["version"], msg, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, jobs))
