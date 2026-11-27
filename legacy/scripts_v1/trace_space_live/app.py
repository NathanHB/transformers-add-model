"""Live trace explorer: serves the no-tests agent runs straight from the jobs bucket.

The bucket is mounted read-only at /data (a Space volume). The page (index.html) asks for
api/index (every no-tests agent run and its trials, summarised) and api/trial?id=<run>/<trial>
(one trial's full trace). Finished trials never change, so their records are cached for good;
runs still going are re-read every REFRESH seconds.
"""

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse

DATA = os.environ.get("DATA", "/data")
HERE = os.path.dirname(os.path.abspath(__file__))
REFRESH = 60
OUT_MAX, PATCH_MAX = 6000, 400_000
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|hf_[A-Za-z0-9]{30,}|CLAUDE_CODE_OAUTH_TOKEN=\S+")
NOTESTS_PROMPT = "Write the tests yourself"


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def clip(s, n=OUT_MAX):
    s = SECRET.sub("[redacted]", s if isinstance(s, str) else json.dumps(s))
    return s if len(s) <= n else s[: n * 2 // 3] + f"\n\n… [{len(s) - n:,} chars clipped] …\n\n" + s[-n // 3:]


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def last_line(path):
    try:
        with open(path, errors="replace") as f:
            return (f.read().strip().splitlines() or [""])[-1][:400]
    except OSError:
        return None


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


def trial_record(run, trial):
    """(summary, full record) of one trial, or None while it hasn't finished."""
    d = os.path.join(DATA, run, trial)
    r = read_json(os.path.join(d, "result.json"))
    m = trial.rsplit("__", 1)[0]
    if r is None:
        return {"run": run, "trial": trial, "model": m, "variant": "notests", "running": True, "reward": None}, None
    name = r.get("task_name") or ""
    rec = {"run": run, "trial": trial, "model": m,
           "variant": "notests" if "notests" in name else "paper" if "paper" in name else "base",
           "reward_orig": ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
           "exception": (r.get("exception_info") or {}).get("exception_type"),
           "exception_msg": clip((r.get("exception_info") or {}).get("exception_message") or "", 2000)}
    ae = r.get("agent_execution") or {}
    if ae.get("started_at") and ae.get("finished_at"):
        rec["agent_min"] = round((ts(ae["finished_at"]) - ts(ae["started_at"])).total_seconds() / 60, 1)
    checks, tests = {}, None
    det = read_json(os.path.join(d, "verifier", "details.json"))
    if det:
        # The maintainers' tests are report-only in the no-tests variant.
        checks = {c["name"]: c["ok"] for c in det["checks"] if not c.get("informational")}
        rec["info"] = {c["name"]: c["ok"] for c in det["checks"] if c.get("informational")}
        tests = det.get("tests")
        if det.get("agent_tests"):
            a = det["agent_tests"]
            rec["agent_tests"] = {k: a.get(k) for k in ("test_files", "own", "reference")}
    rec["checks"], rec["tests"] = checks, tests
    graded_tests = rec["variant"] == "notests" or (tests or {}).get("passed", 0) > 0
    rec["reward"] = float(bool(checks) and all(checks.values()) and graded_tests) if checks else rec["reward_orig"]
    e = read_json(os.path.join(d, "verifier", "equivalence.json"))
    if e:
        w = e.get("weights") or {}
        rec["eq"] = {"ok": e.get("ok"), "logits": (e.get("logits") or {}).get("rel"),
                     "padded": (e.get("logits_padded_rows") or {}).get("rel"), "argmax": e.get("argmax_agreement"),
                     "gen": e.get("generation_equal"), "gen_nocache": e.get("generation_equal_without_cache"),
                     "ref_cache_ok": e.get("reference_cache_consistent"), "error": clip(e.get("error") or "", 600),
                     "unfilled": len(w.get("agent_unfilled") or []), "unused": len(w.get("reference_unused") or []),
                     "renamed": len(w.get("renamed") or [])}
    fid = last_line(os.path.join(d, "verifier", "fidelity.log"))
    if fid is not None:
        rec["fidelity"] = fid
    full = dict(rec)
    t = read_json(os.path.join(d, "agent", "trajectory.json"))
    if t:
        fm = t.get("final_metrics") or {}
        rec["cost"] = fm.get("total_cost_usd")
        rec["tokens"] = {"prompt": fm.get("total_prompt_tokens"), "completion": fm.get("total_completion_tokens"),
                         "cached": fm.get("total_cached_tokens")}
        st = steps(t)
        rec["n_calls"] = sum(len(s["calls"]) for s in st)
        rec["agent_model"] = (t.get("agent") or {}).get("model_name")
        full.update(rec)
        full["instruction"] = st[0]["text"] if st and st[0]["src"] == "user" else ""
        full["steps"] = st[1:] if full["instruction"] else st
    try:
        with open(os.path.join(d, "verifier", "agent.patch"), errors="replace") as f:
            patch = f.read()
        full["patch"] = SECRET.sub("[redacted]", patch[:PATCH_MAX]) + ("\n… [patch clipped]" if len(patch) > PATCH_MAX else "")
    except OSError:
        pass
    return rec, full


class Store:
    def __init__(self):
        self.done = {}        # run/trial -> (summary, full), finished trials only
        self.runs = {}        # run -> "notests" | "other", once known
        self.index, self.built = None, 0
        self.lock = threading.Lock()

    def trials(self, run):
        try:
            return sorted(n for n in os.listdir(os.path.join(DATA, run))
                          if "__" in n and os.path.isdir(os.path.join(DATA, run, n)))
        except OSError:
            return []

    def kind(self, run):
        """'notests' for a claude-code run on the no-tests envs, 'other' otherwise, None if not yet known."""
        if run in self.runs:
            return self.runs[run]
        cfg = read_json(os.path.join(DATA, run, "config.json"))
        if not cfg or not any(a.get("name") == "claude-code" for a in cfg.get("agents") or []):
            k = "other" if cfg else None
        else:
            k = None
            for trial in self.trials(run):
                r = read_json(os.path.join(DATA, run, trial, "result.json"))
                if r:
                    k = "notests" if "notests" in (r.get("task_name") or "") else "other"
                    break
                try:  # still running: the prompt says which variant it is
                    with open(os.path.join(DATA, run, trial, "agent", "claude-code.txt"), errors="replace") as f:
                        if NOTESTS_PROMPT in f.read(200_000):
                            k = "notests"
                            break
                except OSError:
                    pass
        if k:
            self.runs[run] = k
        return k

    def rebuild(self):
        runs = []
        for run in sorted(os.listdir(DATA)):
            if not os.path.isdir(os.path.join(DATA, run)) or self.kind(run) != "notests":
                continue
            recs = []
            for trial in self.trials(run):
                key = f"{run}/{trial}"
                if key in self.done:
                    recs.append(self.done[key][0])
                    continue
                try:
                    rec, full = trial_record(run, trial)
                except Exception as e:  # a half-written file while the job is running
                    rec, full = {"run": run, "trial": trial, "model": trial.rsplit("__", 1)[0], "variant": "notests",
                                 "running": True, "reward": None, "exception": type(e).__name__}, None
                if full is not None:
                    self.done[key] = (rec, full)
                recs.append(rec)
            if recs:
                started = os.path.getmtime(os.path.join(DATA, run, "config.json"))
                runs.append({"run": run, "label": run, "trials": recs, "started": started})
        runs.sort(key=lambda r: -r["started"])
        self.index = {"built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "runs": runs}
        self.built = time.time()

    def get_index(self):
        with self.lock:
            if self.index is None or time.time() - self.built > REFRESH:
                self.rebuild()
            return self.index

    def get_trial(self, key):
        with self.lock:
            if key in self.done:
                return self.done[key][1]
        run, _, trial = key.partition("/")
        if self.kind(run) != "notests" or "/" in trial or trial not in self.trials(run):
            return None
        rec, full = trial_record(run, trial)
        return full or rec


STORE = Store()
PAGE = open(os.path.join(HERE, "index.html"), "rb").read()


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/api/index":
            return self.send(200, json.dumps(STORE.get_index(), separators=(",", ":")).encode(), "application/json")
        if u.path == "/api/trial":
            d = STORE.get_trial((parse_qs(u.query).get("id") or [""])[0])
            if d is None:
                return self.send(404, b'{"error": "no such trial"}', "application/json")
            return self.send(200, json.dumps(d, separators=(",", ":")).encode(), "application/json")
        self.send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=STORE.get_index, daemon=True).start()  # warm the cache
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", 7860))), Handler).serve_forever()
