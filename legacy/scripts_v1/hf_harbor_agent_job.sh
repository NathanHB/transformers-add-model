#!/bin/bash
# HF Job: `harbor run` with a real agent (default: Claude Code + Sonnet 5.5) over the published
# dataset with --env hf-sandbox. Same staging as hf_harbor_oracle_job.sh (task.toml -> private
# Space image, allowlist dropped).
# Env: ENVS or TIER (hard|clean; empty = all), JOB, CONC, FLAVOR, MODEL, PROMPTS (bucket dir of
# <env>.md replacing instruction.md), TASKS (tasks | tasks_paper); secret CLAUDE_CODE_OAUTH_TOKEN.
# Run with the bucket mounted at /data; trials, including the agent traces (agent/: Claude Code
# session logs + ATIF trajectory.json), land at /data/$JOB.
#
# hf-sandbox has no egress control, so the agent can reach anything: the leak check in
# verify.sh (tool calls that fetch the merged code -> reward 0) is the only guard here.
set -eu
: "${CLAUDE_CODE_OAUTH_TOKEN:?secret missing}"
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
pip install -q "harbor[hf-sandbox]==0.24.0"
hf download SaylorTwift/transformers-model-envs --type dataset --local-dir /work/ds > /dev/null
mkdir -p /work/tasks
python3 - "${ENVS:-}" "${TIER:-}" "${PROMPTS:-}" "${TASKS:-tasks}" <<'EOF'
import json, os, re, shutil, sys
want, tier, prompts, tasks = sys.argv[1].split(), sys.argv[2], sys.argv[3], sys.argv[4]
index = "/work/ds/index_paper.jsonl" if tasks == "tasks_paper" else "/work/ds/index.jsonl"
if not want:
    rows = [json.loads(l) for l in open(index)]
    want = [r["task"] for r in rows if not tier or r["tier"] == tier]
for m in want:
    dst = f"/work/tasks/{m}"
    shutil.copytree(f"/work/ds/{tasks}/{m}", dst)
    # Paper variant: without a Dockerfile, harbor unpacks environment/ (the given tests) into the
    # workdir, /app/transformers; the image itself is the same as the base env's.
    if set(os.listdir(f"{dst}/environment")) - {"Dockerfile"}:  # given tests or paper/
        os.remove(f"{dst}/environment/Dockerfile")
    p = f"{dst}/task.toml"
    t = open(p).read()
    t = re.sub(r'(?m)^docker_image = .*$', f'docker_image = "hf.co/spaces/SaylorTwift/tme-{m.replace("_", "-")}"', t)
    t = re.sub(r'(?m)^network_mode = "allowlist"\n', "", t)
    t = re.sub(r'(?ms)^allowed_hosts = \[.*?\]\n', "", t)
    open(p, "w").write(t)
    # Prompt variant (e.g. scripts/minimal_prompt.py output synced to the bucket).
    if prompts:
        shutil.copy(f"/data/{prompts}/{m}.md", f"{dst}/instruction.md")
        if os.path.isfile(f"/data/{prompts}/{m}.forbidden.txt"):  # extra leak-check patterns
            shutil.copy(f"/data/{prompts}/{m}.forbidden.txt", f"{dst}/tests/forbidden.txt")
print(f"{len(want)} tasks staged" + (f" with prompts from {prompts}" if prompts else ""))
EOF
cd /data
# job_timeout is the sandbox idle timeout: Claude Code runs as one long exec, which the default
# 10 min idle shutdown would kill mid-task.
harbor run --path /work/tasks --agent claude-code -m "${MODEL:-anthropic/claude-sonnet-5-5}" \
  --ak disable_web_search=true --ae CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
  --env hf-sandbox --ek flavor="${FLAVOR:-cpu-upgrade}" --ek job_timeout=4h \
  --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-6}" -y || echo "harbor exited $?"
# Traces are kept as-is; make sure the token never landed in them.
if grep -rlF "$CLAUDE_CODE_OAUTH_TOKEN" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
  while read -r f; do sed -i "s|$CLAUDE_CODE_OAUTH_TOKEN|<redacted>|g" "$f"; done < /tmp/leaked
  echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
else
  echo "token scan: clean"
fi
