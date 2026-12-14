"""Judge agent patches of the MIC v1 tasks with the same review judge as the merged PRs (data/plan_mic.json).

  python reviewer-agent/mic_agents.py run <judge> <variant> --prefix <job dir prefix> [...] [--workers 6] [--tasks ...]
      trials in .cache/mic-data/<prefix>*/<task>__*/ (e.g. --prefix mic-kimik31p-lean4-v1)
  python reviewer-agent/mic_agents.py run <judge> <variant> --offline-eval <kimi|kimi_skill|kimi_lean|kimi_lean2>
      the trials mic/lean/offline_eval.py uses for that variant
  python reviewer-agent/mic_agents.py report <judge> [variant ...]   -> data/mic_review_table.md (+ prints it)

Per task -> data/runs/<judge>/<pr>/agent_<variant>.{json,patch,prompt.md,meta.json}. The judge sees what it sees
for a PR snapshot: the hand-written files of the agent's diff (no generated files, conversion scripts or
utils/, as reviewer-agent/bench/rounds.py), and a read-only tree = the PR's parent commit with the agent's patch applied.
The meta records the trial, its reward, and the conversion scripts the agent added (they are not reviewed here,
as for the PRs). One trial per task and variant: the latest with reward 1.0, else the latest.
"""

import argparse
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "bench"))
sys.path.insert(0, HERE)
os.environ.setdefault("JUDGE_SET", "mic")
from common import DATA, GIT, ROOT, dump, load, setfile  # noqa: E402
import run_judge  # noqa: E402

MIC_DATA = os.path.join(ROOT, ".cache", "mic-data")
WEIGHTS = {"blocking": 4, "major": 2, "nit": 0.5}


def jload(issues):
    return sum(WEIGHTS.get(str(i.get("severity")).lower(), 0) for i in issues)


def reward(tdir):
    try:
        r = json.load(open(f"{tdir}/result.json"))
        return ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    except (OSError, ValueError):
        return None


def trials_from_prefixes(prefixes):
    found = collections.defaultdict(list)
    for pre in prefixes:
        for p in glob.glob(os.path.join(MIC_DATA, pre + "*", "*__*", "verifier", "agent.patch")):
            tdir = os.path.dirname(os.path.dirname(p))
            found[os.path.basename(tdir).split("__")[0]].append(tdir)
    out = {}
    for task, dirs in found.items():
        dirs.sort(key=lambda d: os.path.getmtime(f"{d}/verifier/agent.patch"))
        ok = [d for d in dirs if reward(d) == 1.0]
        d = (ok or dirs)[-1]
        out[task] = {"dir": d, "reward": reward(d), "id": os.path.basename(d)}
    return out


def trials_from_offline_eval(variant):
    sys.path.insert(0, os.path.join(ROOT, "mic", "lean"))
    import offline_eval
    return {t: x for (t, v), x in offline_eval.trials().items() if v == variant}


def split_patch(text):
    return [(m.group(1), c) for c in re.split(r"(?m)^(?=diff --git )", text)
            if (m := re.match(r"diff --git a/\S+ b/(\S+)", c))]


def job(judge, variant, p, trial):
    d = f"{DATA}/runs/{judge}/{p['pr']}"
    name = f"agent_{variant}"
    out = f"{d}/{name}.json"
    if os.path.isfile(out):
        return "cached"
    os.makedirs(d, exist_ok=True)
    cfg = run_judge.JUDGES[judge]
    meta = load(f"{DATA}/prs/{p['pr']}/meta.json")
    raw = open(f"{trial['dir']}/verifier/agent.patch", errors="replace").read()
    snap = tempfile.mkdtemp(prefix=f"{p['pr']}_{name}_", dir=run_judge.SNAP)
    t0 = time.time()
    try:
        subprocess.run(f"git -C {GIT} archive {meta['parent']} | tar -x -C {snap}", shell=True, check=True)
        ap = subprocess.run(["git", "apply", "--whitespace=nowarn", "--reject", f"{trial['dir']}/verifier/agent.patch"],
                            cwd=snap, capture_output=True, text=True)
        keep, gen, conv = [], [], []
        whole = cfg.get("full_pr", False)  # the whole PR, as a reviewer sees it (generated files, converters, utils)
        for path, chunk in split_patch(raw):
            full = os.path.join(snap, path)
            is_gen = path.endswith(".py") and os.path.isfile(full) and \
                "automatically generated from" in open(full, errors="replace").read(600)
            if re.search(r"/convert_[^/]*\.py$", path):
                if whole:
                    keep.append(chunk)
                conv.append({"path": path, "added_lines": sum(1 for x in chunk.splitlines()
                                                              if x.startswith("+") and not x.startswith("+++"))})
            elif is_gen:
                gen.append(path)
                if whole:
                    keep.append(chunk)
            elif whole or not path.startswith("utils/"):
                keep.append(chunk)
        full_patch = "".join(keep)
        patch, files = (full_patch, [f for f, _ in split_patch(full_patch)]) if whole else run_judge.cut(full_patch)
        omitted = [f for f, _ in split_patch(full_patch) if f not in files]
        open(f"{d}/{name}.patch", "w").write(patch)
        info = {"variant": variant, "trial": trial["id"], "trial_dir": os.path.relpath(trial["dir"], ROOT),
                "reward": trial["reward"], "apply_rc": ap.returncode, "apply_err": ap.stderr[-500:],
                "conversion_scripts": conv, "generated": gen, "patch_chars": len(patch), "omitted": omitted}
        dump(info, f"{d}/{name}.meta.json")
        if cfg.get("runner") == "max":
            import max_judge
            rc, log, cost = max_judge.review(f"{d}/{name}.patch", p["model"], snap, omitted, gen, f"{out}.tmp",
                                             cfg["model"], prompts_dir=f"{d}/{name}", rulebook=cfg.get("rulebook", False),
                                             full_pr=whole)
            if rc or not os.path.isfile(f"{out}.tmp"):
                open(f"{d}/{name}.err", "w").write(log)
                return f"failed ({rc})"
            ans = load(f"{out}.tmp")
            ans["_run"] = {"judge": judge, "tree": f"{meta['parent']}+{trial['id']}", "omitted": omitted,
                           "files_in_view": files, "patch_chars": len(patch), "seconds": round(time.time() - t0)}
            dump(ans, out)
            os.remove(f"{out}.tmp")
            return f"{len(ans.get('issues', []))} issues, load {jload(ans.get('issues', []))}, ${cost:.2f}"
        extra = run_judge.prepare_snapshot(cfg, snap, p["model"])
        prompt = run_judge.prompt_v2(f"{d}/{name}.patch", p["model"], snap, omitted, gen, cfg["prompt"], extra)
        open(f"{d}/{name}.prompt.md", "w").write(prompt)
        for attempt in range(2):
            try:
                rc, log, cost = run_judge.claude_judge(f"{d}/{name}.prompt.md", snap, f"{out}.tmp", cfg["model"])
                break
            except subprocess.TimeoutExpired:
                print(p["pr"], name, f"timeout, attempt {attempt + 1}", flush=True)
        else:
            return "failed (timeouts)"
        if rc or not os.path.isfile(f"{out}.tmp"):
            open(f"{d}/{name}.err", "w").write(log)
            return f"failed ({rc})"
        ans = load(f"{out}.tmp")
        ans["_run"] = {"judge": judge, "tree": f"{meta['parent']}+{trial['id']}", "omitted": omitted,
                       "files_in_view": files, "patch_chars": len(patch), "seconds": round(time.time() - t0)}
        dump(ans, out)
        os.remove(f"{out}.tmp")
        return f"{len(ans.get('issues', []))} issues, load {jload(ans.get('issues', []))}, ${cost:.2f}"
    finally:
        shutil.rmtree(snap, ignore_errors=True)


def run(a):
    os.makedirs(run_judge.SNAP, exist_ok=True)
    trials = trials_from_offline_eval(a.offline_eval) if a.offline_eval else trials_from_prefixes(a.prefix)
    plan = {p["model"]: p for p in load(setfile("plan"))}
    jobs = [(plan[t], x) for t, x in sorted(trials.items()) if t in plan and (not a.tasks or t in a.tasks)]
    print(f"{len(jobs)} trials ({sum(x['reward'] == 1.0 for _, x in jobs)} with reward 1.0)", flush=True)

    def go(px):
        p, x = px
        try:
            msg = job(a.judge, a.variant, p, x)
        except Exception as e:  # noqa: BLE001
            msg = f"error: {e}"
        print(p["model"], a.variant, x["id"], f"reward={x['reward']}", msg, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, jobs))


def report(a):
    plan = load(setfile("plan"))
    runs = f"{DATA}/runs/{a.judge}"
    variants = a.variants or sorted({os.path.basename(f)[6:-5] for f in glob.glob(f"{runs}/*/agent_*.json")
                                     if not f.endswith((".meta.json", ".match.json"))})
    cols = ["first", "merged", *variants]
    rows, per = [], collections.defaultdict(list)
    for p in sorted(plan, key=lambda p: p["model"]):
        d = f"{runs}/{p['pr']}"
        cells = [p["model"], str(p["targets_total"])]
        for c in cols:
            f = f"{d}/{c if c in ('first', 'merged') else 'agent_' + c}.json"
            if not os.path.isfile(f):
                cells.append("-")
                continue
            iss = load(f).get("issues", [])
            ld = jload(iss)
            blk = sum(str(i.get("severity")).lower() == "blocking" for i in iss)
            mark = ""
            if c not in ("first", "merged"):
                m = load(f"{d}/agent_{c}.meta.json")
                if m["reward"] != 1.0:
                    cells.append(f"({ld:g})")  # failed trial: shown, not counted
                    continue
                mark = "c" if m["conversion_scripts"] else ""
            per[c].append(ld)
            cells.append(f"{ld:g}/{len(iss)}/{blk}{mark}")
        rows.append(cells)

    def med(xs):
        xs = sorted(xs)
        return (xs[len(xs) // 2] + xs[(len(xs) - 1) // 2]) / 2 if xs else None
    hdr = ["task", "real items", *cols]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines.append("| **median load** | " + str(med([p["targets_total"] for p in plan])) + " | "
                 + " | ".join(f"{med(per[c]):g} (n={len(per[c])})" if per[c] else "-" for c in cols) + " |")
    txt = ("cells: weighted load (blocking 4, major 2, nit 0.5) / issues / blocking; `c` = the agent added a "
           "conversion script (not reviewed); (x) = trial failed (not counted). real items = substantive, "
           "code-visible maintainer defects over all rounds of the PR.\n\n" + "\n".join(lines) + "\n")
    open(f"{DATA}/mic_review_table.md", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("judge")
    r.add_argument("variant")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--prefix", nargs="+")
    g.add_argument("--offline-eval")
    r.add_argument("--tasks", nargs="*")
    r.add_argument("--workers", type=int, default=6)
    s = sub.add_parser("report")
    s.add_argument("judge")
    s.add_argument("variants", nargs="*")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)
