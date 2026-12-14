"""Run a review judge on the benchmark snapshots (step 2).

  python reviewer-agent/run_judge.py plan                         -> data/plan.json (which versions of each PR get judged)
  python reviewer-agent/run_judge.py run kimi [--workers 6] [--split dev|test|all] [--prs ...]
                                                         -> data/runs/<judge>/<pr>/<version>.{json,patch,prompt.md}

Versions per PR: `first` = the first reviewed round with >= MIN_TARGETS benchmark items (the draft a maintainer
reviewed in depth), `max` = the round with the most items (if different), `merged` = the merged diff.
The judge gets exactly what review/review_judge.py + review/kimi_judge.py give it today: the same prompt, a
read-only repository snapshot at the version's base commit (`git archive`, no history; removed after the run),
and the patch cut at file boundaries to MAX_PATCH characters (as review/calibrate_review.py did).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
from common import DATA, GIT, ROOT, dump, load, setfile  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(ROOT, "reviewer-agent"))
import review_judge  # noqa: E402

# Judge variants: prompt builder + which tree the judge can read. All run as Kimi through review/kimi_judge.py.
JUDGES = {
    "kimi": {"prompt": "v1", "snapshot": "base"},      # review/review_judge.py prompt, repo at the starting commit
    "kimi_v2": {"prompt": "v2", "snapshot": "head"},   # reviewer-agent/prompts/v2.md, repo at the reviewed commit
    "kimi_v3": {"prompt": "v3", "snapshot": "head", "retrieval": 25},  # v2 + similar past maintainer comments
    "kimi_v4": {"prompt": "v4", "snapshot": "head"},   # v2 + explicit class-by-class reuse pass, no "drop if unsure"
    # Claude Sonnet through `claude -p` (claude_judge below): same prompts and snapshots, read-only tools only
    "sonnet_v2": {"prompt": "v2", "snapshot": "head", "runner": "claude", "model": "sonnet"},
    "sonnet_v4": {"prompt": "v4", "snapshot": "head", "runner": "claude", "model": "sonnet"},
    "sonnet_v2_rep": {"prompt": "v2", "snapshot": "head", "runner": "claude", "model": "sonnet"},  # repeat: judge noise
    # v2 + a canonical reuse pass over CANONICAL_ATLAS.md (reviewer-agent/atlas_catalog.py: itazap's canonical atlas, the
    # classes defined in the snapshot, the model under review excluded) written at the snapshot root
    "sonnet_atlas": {"prompt": "v2_atlas", "snapshot": "head", "runner": "claude", "model": "sonnet", "atlas": True},
    # agentic multi-pass judge (reviewer-agent/max_judge.py): diff only in PATCH.diff (must be read), CANONICAL_ATLAS.md +
    # CONFIG_CATALOG.md in the snapshot, three focused passes (reuse / config / rest) with evidence, then a merge
    "sonnet_max": {"prompt": "max", "snapshot": "head", "runner": "max", "model": "sonnet"},
    # sonnet_max + the maintainers' rulebook (reviewer-agent/rulebook/, from the transformers deep-review skill) in the
    # snapshot: each pass reads its reference files, and a 4th pass sweeps RULES.md / MODEL_ADDITION.md rule by rule
    "sonnet_deep": {"prompt": "max", "snapshot": "head", "runner": "max", "model": "sonnet", "rulebook": True},
    # sonnet_deep for agent PRs, reviewed like a maintainer on GitHub: the whole PR (generated files, conversion
    # scripts, utils/), and the note that the repository checks already pass (mic_agents.py only)
    "sonnet_pr": {"prompt": "max", "snapshot": "head", "runner": "max", "model": "sonnet", "rulebook": True,
                  "full_pr": True},
    # the same judge on Kimi-K3.1-Pro, thinking max (pi + HF Inference Providers via review/kimi_judge.py, read-only tools)
    "kimi_deep": {"prompt": "max", "snapshot": "head", "runner": "max", "model": "huggingface/moonshotai/Kimi-K3.1-Pro:max",
                  "rulebook": True},
}


def prepare_snapshot(cfg, snap, model):
    """Extra read-only files a judge variant gets in its snapshot; returns extra prompt fields."""
    if not cfg.get("atlas"):
        return {}
    import atlas_catalog
    names = atlas_catalog.defined_in_snapshot(snap)
    text, _, _ = atlas_catalog.render(names, exclude_model=model)
    open(os.path.join(snap, "CANONICAL_ATLAS.md"), "w").write(text)
    # the judge rarely opens files on its own (num_turns 1 in most sonnet_v2 runs): the canonical bases go inline
    inline, _, _ = atlas_catalog.render(names, exclude_model=model, canonical_only=True)
    return {"atlas": inline}
CLAUDE_TOOLS = "Read,Grep,Glob"  # read-only; no Bash/Edit/Write/Web*, no MCP
CLAUDE_ASK = ("The task below is your full task: a pull request diff to review and the instructions. Do exactly what it "
              "says, using your read-only tools (Read, Grep, Glob) on the repository snapshot, your working directory. "
              "Your final message must be the JSON answer only.\n\n")


def claude_judge(prompt_file, snap, out, model):
    """Run Claude (`claude -p`, read-only tools, cwd = the snapshot); write the JSON answer to `out`.
    Returns (returncode, log text, cost in USD)."""
    cmd = ["claude", "-p", "--model", model, "--no-session-persistence", "--output-format", "json",
           "--strict-mcp-config", "--tools", CLAUDE_TOOLS, "--allowedTools", CLAUDE_TOOLS,
           "--setting-sources", "user", "--disable-slash-commands"]  # nothing from the snapshot's own .claude/
    r = subprocess.run(cmd, input=CLAUDE_ASK + open(prompt_file).read(), capture_output=True, text=True, cwd=snap,
                       timeout=CALL_TIMEOUT)
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return 1, r.stdout[-4000:] + r.stderr[-4000:], 0
    cost = d.get("total_cost_usd", 0) or 0
    if d.get("is_error"):
        return 1, str(d.get("result"))[-4000:], cost
    text = re.sub(r"^```(?:json)?|```$", "", str(d.get("result", "")).strip(), flags=re.M).strip()
    try:
        ans = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except json.JSONDecodeError:
        return 1, "unparsable answer: " + text[-3000:], cost
    ans["_claude"] = {"cost_usd": cost, "num_turns": d.get("num_turns"), "duration_ms": d.get("duration_ms")}
    dump(ans, out)
    return 0, "", cost
_INDEX = None


def retrieved(patch_text, pr, k):
    global _INDEX
    from retrieve import Index, render
    if _INDEX is None:
        _INDEX = Index()
    return render(_INDEX.search(patch_text, exclude={pr}, k=k))
PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
MIN_TARGETS = 5
MAX_PATCH = 150_000
CALL_TIMEOUT = 2400
SNAP = os.path.join(ROOT, ".cache", "judge-snap")


def plan():
    units = load(setfile("units"))
    out = []
    for x in load(setfile("prs")):
        meta = load(f"{DATA}/prs/{x['pr']}/meta.json")
        n = {r["k"]: sum(u["target"] and u["round"] == r["k"] for u in units if u["pr"] == x["pr"]) for r in meta["rounds"]}
        vs = []
        if n:  # a PR merged without any maintainer review round has only its merged diff to judge
            first = next((k for k in sorted(n) if n[k] >= MIN_TARGETS), max(n, key=n.get))
            best = max(n, key=lambda k: (n[k], -k))
            vs = [{"version": "first", "round": first, "targets": n[first]}]
            if best != first:
                vs.append({"version": "max", "round": best, "targets": n[best]})
        vs.append({"version": "merged", "round": None, "targets": 0})
        out.append({"pr": x["pr"], "model": x["model"], "split": x["split"], "versions": vs,
                    "targets_total": sum(n.values())})
    dump(out, setfile("plan"))
    jobs = sum(len(p["versions"]) for p in out)
    print(f"{len(out)} PRs, {jobs} judge runs; targets covered "
          f"{sum(v['targets'] for p in out for v in p['versions'])}/{sum(p['targets_total'] for p in out)}")


def cut(patch):
    """Keep whole file diffs up to MAX_PATCH characters; return the patch and the files kept."""
    if len(patch) <= MAX_PATCH:
        chunks = re.split(r"(?m)^(?=diff --git )", patch)
    else:
        chunks, size = [], 0
        for c in re.split(r"(?m)^(?=diff --git )", patch):
            if size + len(c) > MAX_PATCH:
                continue  # skip this file, try smaller ones (tests/docs often fit)
            chunks.append(c)
            size += len(c)
    files = [m.group(1) for c in chunks if (m := re.match(r"diff --git a/(\S+) b/", c))]
    return "".join(chunks), files


def prompt_v2(patch_file, model, repo, omitted, generated, template="v2", extra=None):
    ck = load(f"{PROMPTS}/checklist_v2.json")["items"]
    rubric = load(os.path.join(ROOT, "reviewer-agent", "rubric.json"))
    output = dict(rubric["output"])
    output["issues"] = [dict(output["issues"][0], item="<checklist id: " + " | ".join(i["id"] for i in ck) + ">")]
    om = ("\n  These changed files were cut from the diff for size; read them in the repository: "
          + ", ".join(omitted) + ".") if omitted else ""
    return open(f"{PROMPTS}/{template}.md").read().format(**(extra or {}),
        model=model, repo=repo, omitted=om, generated=", ".join(generated) or "(none)",
        checklist="\n".join(f"- `{i['id']}`: {i['ask']}" for i in ck),
        output=json.dumps(output, indent=1), patch=open(patch_file).read())


def job(judge, p, v, sessions):
    d = f"{DATA}/runs/{judge}/{p['pr']}"
    out = f"{d}/{v['version']}.json"
    if os.path.isfile(out):
        return "cached"
    os.makedirs(d, exist_ok=True)
    meta = load(f"{DATA}/prs/{p['pr']}/meta.json")
    cfg = JUDGES[judge]
    if v["round"] is None:
        full, base, head, gen = open(f"{DATA}/prs/{p['pr']}/merged.patch").read(), meta["parent"], meta["merge"], meta["merged_generated"]
    else:
        r = meta["rounds"][v["round"]]
        full, base, head, gen = open(f"{DATA}/prs/{p['pr']}/{r['dir']}/patch.diff").read(), r["base"], r["sha"], r["generated"]
    patch, files = cut(full)
    all_files = [m.group(1) for m in re.finditer(r"(?m)^diff --git a/(\S+) b/", full)]
    omitted = [f for f in all_files if f not in files]
    tree = base if cfg["snapshot"] == "base" else head
    open(f"{d}/{v['version']}.patch", "w").write(patch)
    snap = tempfile.mkdtemp(prefix=f"{p['pr']}_{v['version']}_", dir=SNAP)
    t0 = time.time()
    try:
        subprocess.run(f"git -C {GIT} archive {tree} | tar -x -C {snap}", shell=True, check=True)
        if cfg.get("runner") == "max":
            import max_judge
            rc, log, _ = max_judge.review(f"{d}/{v['version']}.patch", p["model"], snap, omitted, gen, f"{out}.tmp",
                                          cfg["model"], prompts_dir=f"{d}/{v['version']}", rulebook=cfg.get("rulebook", False))
            if rc or not os.path.isfile(f"{out}.tmp"):
                open(f"{d}/{v['version']}.err", "w").write(log)
                return f"failed ({rc})"
            ans = load(f"{out}.tmp")
            ans["_run"] = {"judge": judge, "tree": tree, "omitted": omitted, "files_in_view": files,
                           "patch_chars": len(patch), "seconds": round(time.time() - t0)}
            dump(ans, out)
            os.remove(f"{out}.tmp")
            return (f"{len(ans['issues'])} issues, ${ans['_claude']['cost_usd']:.2f}, tools "
                    f"{[a.get('n_tool_calls') for x in ans['_passes'] for a in x['attempts']]}, {round(time.time() - t0)}s")
        extra = prepare_snapshot(cfg, snap, p["model"])
        if cfg["prompt"] == "v1":
            prompt = review_judge.prompt(f"{d}/{v['version']}.patch", p["model"], repo=snap)
        else:
            if cfg.get("retrieval"):
                extra["retrieved"] = retrieved(patch, p["pr"], cfg["retrieval"])
            prompt = prompt_v2(f"{d}/{v['version']}.patch", p["model"], snap, omitted, gen, cfg["prompt"], extra)
        open(f"{d}/{v['version']}.prompt.md", "w").write(prompt)
        if cfg.get("runner") == "claude":
            for attempt in range(2):
                try:
                    rc, log, _ = claude_judge(f"{d}/{v['version']}.prompt.md", snap, f"{out}.tmp", cfg["model"])
                    break
                except subprocess.TimeoutExpired:
                    print(p["pr"], v["version"], f"timeout after {CALL_TIMEOUT}s, attempt {attempt + 1}", flush=True)
            else:
                return "failed (timeouts)"
            r = subprocess.CompletedProcess([], rc, log, "")
        elif judge in JUDGES:
            for attempt in range(3):  # a dropped inference connection hung pi for 23h once: bound each call
                try:
                    r = subprocess.run([sys.executable, os.path.join(ROOT, "reviewer-agent", "kimi_judge.py"), f"{d}/{v['version']}.prompt.md",
                                        snap, f"{out}.tmp", "--sessions", sessions], capture_output=True, text=True,
                                       timeout=CALL_TIMEOUT)
                    break
                except subprocess.TimeoutExpired:
                    print(p["pr"], v["version"], f"timeout after {CALL_TIMEOUT}s, attempt {attempt + 1}", flush=True)
            else:
                return "failed (timeouts)"
        else:
            raise SystemExit(f"unknown judge {judge}")
        if r.returncode or not os.path.isfile(f"{out}.tmp"):
            open(f"{d}/{v['version']}.err", "w").write(r.stdout[-4000:] + r.stderr[-4000:])
            return f"failed ({r.returncode})"
        ans = load(f"{out}.tmp")
        ans["_run"] = {"judge": judge, "tree": tree, "omitted": omitted, "files_in_view": files, "patch_chars": len(patch),
                       "seconds": round(time.time() - t0)}
        dump(ans, out)
        os.remove(f"{out}.tmp")
        return f"{len(ans.get('issues', []))} issues, {round(time.time() - t0)}s"
    finally:
        shutil.rmtree(snap, ignore_errors=True)


def run(judge, workers, split, prs):
    os.makedirs(SNAP, exist_ok=True)
    pl = [p for p in load(setfile("plan")) if (split == "all" or p["split"] == split) and (not prs or p["pr"] in prs)]
    jobs = [(p, v) for p in pl for v in p["versions"]]
    sessions = f"{DATA}/runs/{judge}/_sessions"

    def go(pv):
        p, v = pv
        try:
            msg = job(judge, p, v, f"{sessions}/{p['pr']}_{v['version']}")
        except Exception as e:  # noqa: BLE001 -- report and keep going
            msg = f"error: {e}"
        print(p["pr"], v["version"], msg, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, jobs))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["plan", "run"])
    a.add_argument("judge", nargs="?")
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--split", default="all")
    a.add_argument("--prs", nargs="*", type=int)
    a = a.parse_args()
    plan() if a.cmd == "plan" else run(a.judge, a.workers, a.split, a.prs)
