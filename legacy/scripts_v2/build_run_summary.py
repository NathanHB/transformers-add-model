"""One trial of a Harbor run -> data/v2/runs/<run>__<env>.json for the explainer Space.

  python3 scripts/v2/build_run_summary.py <run> <env> <trial dir> <agent.patch> --notes notes.json \
      [--regrade <verifier logs dir>] [--judge <judge answer.json>]

<trial dir> holds the trial's result.json, agent/trajectory.json (or trajectory.json) and verifier/details.json
(or details.json, equivalence.json), as downloaded from the jobs bucket. --regrade is a local verify.sh run of the
same patch with the current grader. --judge is a review_judge.py answer for the patch.
The trace keeps every step (reasoning, message, tool calls, results), each text truncated.
"""

import argparse
import json
import os
import re
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CUT = {"reasoning": 1500, "message": 3000, "args": 800, "result": 1500}


def find(d, *names):
    return next((os.path.join(d, n) for n in names if os.path.isfile(os.path.join(d, n))), None)


def cut(text, n):
    text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return text if len(text) <= n else text[:n] + f" … [{len(text) - n} more chars]"


def when(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None


def what(call):
    a = call.get("arguments") or {}
    for k in ("command", "path", "file_path", "pattern", "query"):
        if k in a:
            return str(a[k]).splitlines()[0][:200] if a[k] else ""
    return json.dumps(a)[:200]


def results(step):
    obs = step.get("observation") or {}
    items = obs.get("results", []) if isinstance(obs, dict) else []
    return [cut(r.get("content", ""), CUT["result"]) for r in items]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("env")
    p.add_argument("trial")
    p.add_argument("patch")
    p.add_argument("--notes", required=True)
    p.add_argument("--regrade")
    p.add_argument("--judge")
    a = p.parse_args()

    result = json.load(open(find(a.trial, "result.json")))
    traj = json.load(open(find(a.trial, "agent/trajectory.json", "trajectory.json")))
    runtime = json.load(open(find(a.trial, "verifier/details.json", "details.json")))
    reward = int(open(find(a.trial, "verifier/reward.txt", "reward.txt")).read().strip())
    graded = a.regrade or a.trial
    details = json.load(open(find(graded, "details.json", "verifier/details.json")))
    equivalence = json.load(open(find(graded, "equivalence.json", "verifier/equivalence.json")))

    steps = traj.get("steps", [])
    t0 = when(steps[0]["timestamp"]) if steps else None
    trace, calls = [], []
    for s in steps:
        t = int((when(s["timestamp"]) - t0).total_seconds()) if t0 and s.get("timestamp") else None
        tc = s.get("tool_calls") or []
        for c in tc:
            calls.append({"t": t, "tool": c.get("function_name", "?"), "what": what(c)})
        trace.append({"t": t, "source": s.get("source"),
                      "reasoning": cut(s["reasoning_content"], CUT["reasoning"]) if s.get("reasoning_content") else "",
                      "message": cut(s.get("message") or "", CUT["message"]),
                      "calls": [{"tool": c.get("function_name", "?"), "args": cut(c.get("arguments", {}), CUT["args"])} for c in tc],
                      "results": results(s)})
    final = next((s["message"] for s in reversed(steps) if s.get("source") == "agent" and s.get("message")), "")
    minutes = round((when(result["finished_at"]) - when(result["started_at"])).total_seconds() / 60) \
        if result.get("finished_at") and result.get("started_at") else None
    fm = traj.get("final_metrics") or {}
    files = sorted(set(re.findall(r"^diff --git a/(\S+) b/", open(a.patch).read(), re.M)))

    out = {
        "run": a.run, "env": a.env, "agent": traj.get("agent", {}).get("name", "agent"),
        "model": (steps[1].get("model_name") if len(steps) > 1 else "") or traj.get("agent", {}).get("model_name", ""),
        "reward": reward, "reward_note": "at run time" + ("; checks and equivalence below are from a regrade with the current grader" if a.regrade else ""),
        "minutes": minutes, "cost_usd": (result.get("agent_result") or {}).get("cost_usd"),
        "tokens": {"prompt": fm.get("total_prompt_tokens"), "cached": fm.get("total_cached_tokens"),
                   "completion": fm.get("total_completion_tokens")},
        "checks": [{"name": c["name"], "ok": c["ok"]} for c in details["checks"] if not c.get("informational")],
        "runtime_failed": [c["name"] for c in runtime["checks"] if not c["ok"] and not c.get("informational")],
        "review_checks": details.get("review"),
        "equivalence": equivalence,
        "files": files, "tool_calls": calls, "final_message": final,
        "notes": json.load(open(a.notes)), "trace": trace,
    }
    if a.judge:
        j = json.load(open(a.judge))
        w = {"blocking": 4, "major": 2, "nit": 0.5}
        sev = {k: sum(i.get("severity") == k for i in j.get("issues", [])) for k in w}
        out["judge"] = {"load": sum(w[k] * n for k, n in sev.items()), "by_severity": sev,
                        "rounds": j.get("rounds_estimate"), "issues": j.get("issues", [])}
    path = os.path.join(ROOT, "data", "v2", "runs", f"{a.run}__{a.env}.json")
    json.dump(out, open(path, "w"))
    print(f"{path}: reward {reward}, {len(trace)} steps, {len(calls)} tool calls, {os.path.getsize(path) // 1024} KB")


if __name__ == "__main__":
    main()
