"""Unattended code / review loop: wait for a revise run, judge its patch, build and launch the next round.

  python infra/review_loop.py <model> --round N --job <job_id> [--max-rounds 8] [--stop-load 5]

Round N is the running job of task <model>_revise<N> (round 1's task is <model>_revise). Each finished round:
download the patch and the grade from the jobs bucket, judge it with review/kimi_judge.py on the starting-commit
snapshot, score it, and append a line to the log. It stops when the reward is 1 and the review load is at most
--stop-load, when the load hasn't improved for two rounds, or at --max-rounds; otherwise it builds round N+1
(build.py revise, --failing when the reward is 0), publishes its image and dataset entry (both private), and
launches it with infra/launch.sh. Tokens are only read by the scripts that send them.
"""

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUCKET = "SaylorTwift/transformers-model-envs-jobs"
DATASET = "SaylorTwift/transformers-add-model"
HUBPY = os.environ.get("HUBPY", "/usr/bin/python3")  # a Python with huggingface_hub
OUT = os.path.expanduser("~/repos/transformers-model-envs/data/v2/review_traces/kimi")
SNAPSHOTS = {"deepseek_v4": "~/repos/transformers-model-envs/work/calib_repos/r01",
             "minimax_m2": "~/repos/transformers-model-envs/work/calib_repos/r00"}


def sh(*cmd, check=True, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}: {r.stderr[-2000:]}")
    return r.stdout


def log(path, **entry):
    entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


SERIES = ""  # suffix for a restarted series of rounds (--series), so names don't clash with earlier rounds


def task_name(model, n):
    return f"{model}_revise" if n == 1 else f"{model}_revise{n}{SERIES}"


JOB_PREFIX = {"deepseek_v4": "tam-ds-kimik31-dsv4-revise", "minimax_m2": "tam-ds-kimik31-revise"}


def job_name(model, n):
    return f"{JOB_PREFIX[model]}{n}{SERIES}"


def wait_job(job):
    while True:
        out = sh("hf", "jobs", "inspect", job, check=False)
        for stage in ("COMPLETED", "ERROR", "CANCELED"):
            if f"'stage': '{stage}'" in out:
                return stage
        time.sleep(180)


def fetch(job_dir, dest):
    """The trial's verifier outputs, or None if the trial produced no patch (infra failure)."""
    files = sh("hf", "buckets", "list", BUCKET, "-R").split("\n")
    trials = sorted({f.split()[-1].split("/verifier/")[0] for f in files
                     if f.strip() and f.split()[-1].startswith(job_dir + "/") and "/verifier/agent.patch" in f})
    if not trials:
        return None
    os.makedirs(dest, exist_ok=True)
    for f in ("agent.patch", "reward.txt", "details.json", "equivalence.json", "review.json"):
        sh("hf", "buckets", "cp", f"hf://buckets/{BUCKET}/{trials[-1]}/verifier/{f}", f"{dest}/{f}", check=False)
    return dest


def judge(model, n, dest):
    blind = f"{OUT}/blind/kimi"
    os.makedirs(blind, exist_ok=True)
    tag = f"{model}_r{n}"
    snap = os.path.expanduser(SNAPSHOTS[model])
    prompt = sh("python3", f"{ROOT}/review/review_judge.py", "prompt", f"{dest}/agent.patch", model, "--repo", snap)
    open(f"{blind}/{tag}.md", "w").write(prompt)
    sh("python3", f"{ROOT}/review/kimi_judge.py", f"{blind}/{tag}.md", snap, f"{blind}/{tag}.answer.json",
       "--sessions", f"{blind}/{tag}.sessions")
    score = json.loads(sh("python3", f"{ROOT}/review/review_judge.py", "score", f"{blind}/{tag}.answer.json"))
    json.dump(score, open(f"{blind}/{tag}.judge.json", "w"), indent=1)
    return f"{blind}/{tag}.answer.json", score


def private(kind, repo):
    code = (f"from huggingface_hub import HfApi; a=HfApi(); "
            f"print(a.{'space_info' if kind == 'space' else 'dataset_info'}('{repo}').private)")
    return sh(HUBPY, "-c", code).strip() == "True"


def launch_next(model, n, patch, answer, failing):
    name = task_name(model, n)
    args = ["python3", "build.py", "revise", model, "--start", patch, "--review", answer, "--name", name]
    sh(*(args + (["--failing"] if failing else [])), cwd=ROOT)
    spec = json.load(open(f"{ROOT}/models/{model}.json"))
    wt = f"{ROOT}/.cache/work/loop-check"
    sh("git", "-C", f"{ROOT}/.cache/transformers", "worktree", "add", "-q", "-f", "--detach", wt, spec["parent"])
    try:
        sh("git", "-C", wt, "apply", "--check", f"{ROOT}/tasks/{name}/environment/start.patch")
    finally:
        sh("git", "-C", f"{ROOT}/.cache/transformers", "worktree", "remove", "--force", wt, check=False)
    leaks = sh("grep", "-rlE", r"hf_[A-Za-z0-9]{30,}|sk-ant-[A-Za-z0-9_-]{20,}", f"{ROOT}/tasks/{name}", check=False)
    if leaks.strip():
        raise RuntimeError(f"secret-like strings in the task: {leaks}")
    sh(HUBPY, "infra/images.py", "create", name, cwd=ROOT)
    space = f"SaylorTwift/{name.replace('_', '-')}-sandbox"
    if not private("space", space) or not private("dataset", DATASET):
        raise RuntimeError("image Space or dataset is not private: stopping")
    sh("hf", "upload", DATASET, f"tasks/{name}", name, "--repo-type", "dataset",
       "--commit-message", f"Add {name}", cwd=ROOT)
    for _ in range(120):
        status = sh(HUBPY, "infra/images.py", "status", name, cwd=ROOT, check=False)
        if " RUNNING" in status:
            break
        if "ERROR" in status or "FAIL" in status:
            raise RuntimeError(f"image build failed: {status}")
        time.sleep(60)
    out = sh("bash", "infra/launch.sh", job_name(model, n), name, cwd=ROOT,
             env=dict(os.environ, AGENT="pi", MODEL="moonshotai/Kimi-K3.1-Pro"))
    return out.split("id=")[-1].split()[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--job", help="the running job of round N (or use --launch-from)")
    p.add_argument("--launch-from", help="instead of waiting for a job: the finished round N's directory (agent.patch, "
                   "reward.txt) and --review, used to build and launch round N+1")
    p.add_argument("--review", help="the judge's answer for --launch-from")
    p.add_argument("--series", default="", help="suffix for this series' task and job names, e.g. b")
    p.add_argument("--max-rounds", type=int, default=8)
    p.add_argument("--stop-load", type=float, default=5.0)
    a = p.parse_args()
    logf = f"{OUT}/{a.model}_loop.jsonl"
    global SERIES
    SERIES = a.series
    n, job, history, retried = a.round, a.job, [], False
    if a.launch_from:
        src = a.launch_from
        reward = int((open(f"{src}/reward.txt").read().strip() if os.path.isfile(f"{src}/reward.txt") else "") or 0)
        n += 1
        job = launch_next(a.model, n, f"{src}/agent.patch", a.review, failing=reward == 0)
        log(logf, round=n, launched=job, task=task_name(a.model, n), launched_from=src)
    while True:
        stage = wait_job(job)
        dest = fetch(job_name(a.model, n), f"{OUT}/{task_name(a.model, n)}")
        if dest is None:
            log(logf, round=n, job=job, stage=stage, result="no patch (infra failure)")
            if retried:
                log(logf, round=n, stop="infra failure twice")
                return
            retried = True
            job = sh("bash", "infra/launch.sh", job_name(a.model, n) + "-retry", task_name(a.model, n), cwd=ROOT,
                     env=dict(os.environ, AGENT="pi", MODEL="moonshotai/Kimi-K3.1-Pro")).split("id=")[-1].split()[0]
            log(logf, round=n, relaunched=job)
            continue
        retried = False
        # No reward.txt (e.g. the verifier timed out) counts as 0.
        reward = int((open(f"{dest}/reward.txt").read().strip() if os.path.isfile(f"{dest}/reward.txt") else "") or 0)
        details = json.load(open(f"{dest}/details.json"))
        failed = [c["name"] for c in details.get("checks", []) if c.get("ok") is False]
        for attempt in range(4):
            try:
                answer, score = judge(a.model, n, dest)
                break
            except RuntimeError as e:
                log(logf, round=n, judge_error=str(e)[-300:], attempt=attempt + 1)
                time.sleep(900)
        else:
            log(logf, round=n, stop="judge failed 4 times")
            return
        history.append(score["review_load"])
        log(logf, round=n, job=job, reward=reward, failed=failed, load=score["review_load"],
            by_severity=score["by_severity"], issues=score["issues"])
        if reward == 1 and score["review_load"] <= a.stop_load:
            log(logf, round=n, stop=f"reward 1 and load {score['review_load']} <= {a.stop_load}")
            return
        if len(history) >= 3 and min(history[-2:]) >= history[-3]:
            log(logf, round=n, stop=f"load not improving for two rounds: {history[-3:]}")
            return
        if n >= a.max_rounds:
            log(logf, round=n, stop=f"max rounds {a.max_rounds}")
            return
        n += 1
        job = launch_next(a.model, n, f"{dest}/agent.patch", answer, failing=reward == 0)
        log(logf, round=n, launched=job, task=task_name(a.model, n))


if __name__ == "__main__":
    sys.exit(main())
