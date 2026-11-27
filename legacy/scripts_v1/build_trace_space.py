"""Build the trace explorer Space (static site) from agent runs in the jobs bucket.

  python3 scripts/build_trace_space.py <out_dir> <run>[:label] ...
  hf upload SaylorTwift/transformers-model-envs-traces <out_dir> --type space --private

Each run is a harbor job dir in the bucket. Finished trials are re-graded with the current
leak_check.py (the published reward is kept as reward_orig). Writes <out_dir>/index.html: the page
from scripts/trace_space/ with all the trace data embedded (gzip + base64), plus the Space README.
"""

import base64
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUCKET = "SaylorTwift/transformers-model-envs-jobs"
FILES = {"result.json": "result.json", "verifier/details.json": "details.json", "verifier/fidelity.log": "fidelity.log",
         "verifier/visible_tests.txt": "visible.txt", "verifier/agent.patch": "agent.patch",
         "verifier/pytest.log": "pytest.log", "agent/trajectory.json": "logs/trajectory.json",
         "verifier/equivalence.json": "equivalence.json"}
OUT_MAX, PATCH_MAX = 6000, 400_000
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|hf_[A-Za-z0-9]{30,}|CLAUDE_CODE_OAUTH_TOKEN=\S+")


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def clip(s, n=OUT_MAX):
    s = SECRET.sub("[redacted]", s if isinstance(s, str) else json.dumps(s))
    return s if len(s) <= n else s[: n * 2 // 3] + f"\n\n… [{len(s) - n:,} chars clipped] …\n\n" + s[-n // 3:]


def fetch(run, trial, cache):
    d = os.path.join(cache, run, trial)
    os.makedirs(os.path.join(d, "logs"), exist_ok=True)
    for src, dst in FILES.items():
        for _ in range(3):  # bucket reads fail now and then
            if os.path.exists(os.path.join(d, dst)):
                break
            subprocess.run(["hf", "buckets", "cp", f"hf://buckets/{BUCKET}/{run}/{trial}/{src}", os.path.join(d, dst)],
                           capture_output=True)
    return d


def steps(traj):
    out, t0 = [], None
    for s in traj["steps"]:
        t = ts(s.get("timestamp"))
        t0 = t0 or t
        obs = {r.get("source_call_id"): r.get("content") for r in (s.get("observation") or {}).get("results", [])}
        calls = []
        for c in s.get("tool_calls") or []:
            args = c.get("arguments") or {}
            calls.append({"name": c.get("function_name"),
                          "args": {k: clip(v, 20000) for k, v in args.items()} if isinstance(args, dict) else clip(args),
                          "out": clip(obs.get(c.get("tool_call_id")) or "")})
        m = s.get("metrics") or {}
        out.append({"t": round((t - t0).total_seconds()) if t else None, "src": s.get("source"),
                    "text": clip(s.get("message") or "", 20000), "think": clip(s.get("reasoning_content") or "", 20000),
                    "calls": calls, "cost": m.get("cost_usd")})
    return out


def trial_record(run, trial, d):
    m = trial.rsplit("__", 1)[0]
    r = json.load(open(os.path.join(d, "result.json")))
    name = r.get("task_name") or ""
    variant = "notests" if "notests" in name else "paper" if "paper" in name else "base"
    rec = {"run": run, "trial": trial, "model": m, "variant": variant,
           "reward_orig": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
           "exception": (r.get("exception_info") or {}).get("exception_type"),
           "exception_msg": clip((r.get("exception_info") or {}).get("exception_message") or "", 2000)}
    ae = r.get("agent_execution") or {}
    if ae.get("started_at") and ae.get("finished_at"):
        rec["agent_min"] = round((ts(ae["finished_at"]) - ts(ae["started_at"])).total_seconds() / 60, 1)
    checks, tests = {}, None
    if os.path.exists(os.path.join(d, "details.json")):
        det = json.load(open(os.path.join(d, "details.json")))
        # Informational checks (the maintainers' tests in the no-tests variant) are reported, not graded.
        checks = {c["name"]: c["ok"] for c in det["checks"] if not c.get("informational")}
        rec["info"] = {c["name"]: c["ok"] for c in det["checks"] if c.get("informational")}
        tests = det.get("tests")
        if det.get("agent_tests"):
            a = det["agent_tests"]
            rec["agent_tests"] = {k: a.get(k) for k in ("test_files", "own", "reference")}
    traj = os.path.join(d, "logs", "trajectory.json")
    if os.path.exists(traj) and checks:
        env = os.path.join(ROOT, {"paper": "envs_paper", "notests": "envs_notests"}.get(variant, "envs"), m, "tests")
        p = subprocess.run([sys.executable, "-I", os.path.join(env, "leak_check.py"), os.path.join(d, "logs"), m],
                           capture_output=True, text=True)
        checks["no_upstream_leak"] = p.returncode == 0
        rec["leak_hits"] = p.stdout.strip()
    rec["checks"], rec["tests"] = checks, tests
    graded_tests = variant == "notests" or (tests or {}).get("passed", 0) > 0
    rec["reward"] = float(bool(checks) and all(checks.values()) and graded_tests) if checks else rec["reward_orig"]
    p = os.path.join(d, "equivalence.json")
    if os.path.exists(p):
        try:
            e = json.load(open(p))
        except ValueError:
            e = {}
        w = e.get("weights") or {}
        rec["eq"] = {"ok": e.get("ok"), "logits": (e.get("logits") or {}).get("rel"),
                     "padded": (e.get("logits_padded_rows") or {}).get("rel"), "argmax": e.get("argmax_agreement"),
                     "gen": e.get("generation_equal"), "gen_nocache": e.get("generation_equal_without_cache"),
                     "ref_cache_ok": e.get("reference_cache_consistent"), "error": clip(e.get("error") or "", 600),
                     "unfilled": len(w.get("agent_unfilled") or []), "unused": len(w.get("reference_unused") or []),
                     "renamed": len(w.get("renamed") or [])}
    for f, k in [("fidelity.log", "fidelity"), ("visible.txt", "visible")]:
        p = os.path.join(d, f)
        if os.path.exists(p):
            rec[k] = (open(p, errors="replace").read().strip().splitlines() or [""])[-1][:400]
    p = os.path.join(d, "pytest.log")
    if os.path.exists(p):
        lines = open(p, errors="replace").read().splitlines()
        rec["pytest_fail"] = [l[:300] for l in lines if l.startswith(("FAILED ", "ERROR "))][:60]
        rec["pytest_summary"] = next((l for l in reversed(lines) if re.search(r"\d+ (passed|failed)", l)), "")[:300]
    full = dict(rec)
    if os.path.exists(traj):
        t = json.load(open(traj))
        fm = t.get("final_metrics") or {}
        rec["cost"] = fm.get("total_cost_usd")
        rec["tokens"] = {"prompt": fm.get("total_prompt_tokens"), "completion": fm.get("total_completion_tokens"),
                         "cached": fm.get("total_cached_tokens")}
        st = steps(t)
        rec["n_calls"] = sum(len(s["calls"]) for s in st)
        rec["tools"] = {}
        for s in st:
            for c in s["calls"]:
                rec["tools"][c["name"]] = rec["tools"].get(c["name"], 0) + 1
        rec["agent_model"] = (t.get("agent") or {}).get("model_name")
        full.update(rec)
        full["instruction"] = st[0]["text"] if st and st[0]["src"] == "user" else ""
        full["steps"] = st[1:] if full["instruction"] else st
    p = os.path.join(d, "agent.patch")
    if os.path.exists(p):
        patch = open(p, errors="replace").read()
        full["patch"] = SECRET.sub("[redacted]", patch[:PATCH_MAX]) + ("\n… [patch clipped]" if len(patch) > PATCH_MAX else "")
    return rec, full


def main():
    args = sys.argv[1:]
    only = None
    if args and args[0].startswith("--variant="):
        only = args.pop(0).split("=", 1)[1]
    out = args[0]
    runs = [a.split(":", 1) + [None] if ":" not in a else a.split(":", 1) for a in args[1:]]
    cache = os.path.join(tempfile.gettempdir(), "trace_space_cache")
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "scripts", "trace_space", "README.md"), os.path.join(out, "README.md"))
    index, data = [], {}
    for run, label in [(r[0], r[1]) for r in runs]:
        listing = subprocess.run(["hf", "buckets", "list", f"{BUCKET}/{run}", "-R"], capture_output=True, text=True).stdout
        trials = sorted({p.split("/")[1] for p in (l.split()[-1] for l in listing.splitlines() if l.split())
                         if p.endswith("/result.json") and p.count("/") == 2})
        recs = []
        for trial in trials:
            d = fetch(run, trial, cache)
            if not os.path.exists(os.path.join(d, "result.json")):
                print(f"{run}/{trial}: no result.json, skipped", flush=True)
                continue
            rec, full = trial_record(run, trial, d)
            if only and rec["variant"] != only:
                continue
            data[f"{run}/{trial}"] = full
            recs.append(rec)
            print(f"{run}/{trial}: reward {rec['reward']}", flush=True)
        if recs:
            index.append({"run": run, "label": label or run, "trials": recs})
    blob = json.dumps({"built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "runs": index, "trials": data},
                      separators=(",", ":"))
    if SECRET.search(blob):
        sys.exit("secret-looking string in the trace data")
    # Embedded in the page: a private Space only serves the page itself with a signed URL, so any
    # other file the page fetches needs the huggingface.co cookie, which Safari doesn't send.
    page = open(os.path.join(ROOT, "scripts", "trace_space", "index.html")).read()
    packed = base64.b64encode(gzip.compress(blob.encode(), 9)).decode()
    page = page.replace("<!--DATA-->", f'<script type="application/gzip+base64" id="data">{packed}</script>')
    if os.environ.get("ARTIFACT"):
        # claude.ai Artifact: the host adds the document skeleton (charset, viewport), so ship the
        # head's title/styles and the body's content only.
        head = re.search(r"<head>(.*?)</head>", page, re.S).group(1)
        head = re.sub(r'<meta (charset|name="viewport")[^>]*>\n?', "", head)
        page = head + re.search(r"<body>(.*?)</body>", page, re.S).group(1)
        if os.environ.get("TITLE"):
            page = re.sub(r"<title>.*?</title>", f"<title>{os.environ['TITLE']}</title>", page, count=1)
    open(os.path.join(out, "index.html"), "w").write(page)
    print(f"index.html: {len(page) / 1e6:.1f} MB ({len(blob) / 1e6:.1f} MB of data before gzip)")


if __name__ == "__main__":
    main()
