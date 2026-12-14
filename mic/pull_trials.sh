#!/bin/bash
# Pull finished trials of a job and print verdict + trajectory checks.  bash mic/pull_trials.sh <job> <local dir>
R=/Users/nathan_habib/repos/transformers-add-model; cd $R
J=$1; D=$2; B=hf://buckets/SaylorTwift/transformers-model-envs-jobs/$J; mkdir -p $D
for t in $(hf buckets ls $B/ 2>/dev/null | grep -o "[a-z_0-9]*__[A-Za-z0-9]*"); do
  [ -f $D/$t/result.json ] && continue
  hf buckets ls $B/$t/ 2>/dev/null | grep -q "result.json" || continue
  hf buckets sync $B/$t $D/$t --exclude "agent/pi.txt" --exclude "agent/pi/*" >/dev/null 2>&1 &
done
wait
python3 - "$D" <<'PY'
import json, os, re, sys, glob
D = sys.argv[1]
for t in sorted(os.listdir(D)):
    p = os.path.join(D, t)
    if not os.path.isfile(os.path.join(p, "result.json")):
        continue
    r = json.load(open(os.path.join(p, "result.json")))
    rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    exc = r.get("exception_info")
    eq = os.path.join(p, "verifier", "equivalence.log")
    routes = [l.strip()[:120] for l in open(eq)] if os.path.isfile(eq) else []
    routes = [l for l in routes if re.match(r"(random|overfit)-", l)]
    det = os.path.join(p, "verifier", "details.json")
    failed = [c["name"] for c in json.load(open(det))["checks"] if not c["ok"]] if os.path.isfile(det) else ["no details"]
    calls, net, grader = 0, 0, 0
    tj = os.path.join(p, "agent", "trajectory.json")
    if os.path.isfile(tj):
        cmds = []
        def walk(o):
            if isinstance(o, dict):
                if "function_name" in o and "arguments" in o: cmds.append((o["function_name"], json.dumps(o["arguments"])))
                for v in o.values(): walk(v)
            elif isinstance(o, list):
                for x in o: walk(x)
        try:
            walk(json.load(open(tj)).get("steps", []))
        except ValueError:
            calls = -1
        calls = len(cmds)
        bash = [a for n, a in cmds if n == "bash"]
        net = sum(bool(re.search(r"curl |wget |urllib|requests\.get|hf_hub_download|snapshot_download|hf download|git clone|pip install", a)) for a in bash)
        grader = sum(bool(re.search(r"/tests/|verify\.sh|/logs/verifier", a)) for a in bash)
    patch = os.path.join(p, "verifier", "agent.patch")
    shared = []
    if os.path.isfile(patch):
        m = t.split("__")[0]
        shared = [f for f in re.findall(r"^diff --git a/(\S+)", open(patch).read(), re.M)
                  if f"/{m}/" not in f and not re.search(r"docs/|models/auto/|__init__\.py|dummy_|models/__init__", f)]
    print(f"{t:24s} reward={rew} {'EXC '+str(exc)[:80] if exc else ''}| failed={failed} | net={net} grader={grader} calls={calls} | shared={shared}")
    for l in routes: print("     ", l)
PY
