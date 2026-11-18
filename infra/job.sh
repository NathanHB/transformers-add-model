#!/bin/bash
# HF Job: `harbor run` on the tasks with --env hf-sandbox; trials land at /data/$JOB (the jobs bucket).
# Tasks come from the dataset $DATASET (default) or, with DATASET empty, from the bucket at /data/$TASKS.
# Each task runs on its private Space image hf.co/spaces/$IMAGE_PREFIX-<model> (infra/images.py), which
# already holds the original code and tools, so environment/ ships only the Dockerfile.
# Claude Code gets the tasks' system prompt (system.md next to them) appended to its own.
# Env: AGENT (claude-code | oracle | nop), ENVS (space-separated; empty = all), JOB, CONC, FLAVOR, MODEL,
# DATASET, TASKS, IMAGE_PREFIX; secret HF_TOKEN, and CLAUDE_CODE_OAUTH_TOKEN for claude-code.
#
# hf-sandbox has no egress control (the task's network allowlist is dropped): the leak check in
# verify.sh is the only guard.
set -eu
AGENT=${AGENT:-claude-code}
[ "$AGENT" != claude-code ] || : "${CLAUDE_CODE_OAUTH_TOKEN:?secret missing}"
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
pip install -q "harbor[hf-sandbox]==0.24.0"
DATASET=${DATASET-SaylorTwift/transformers-add-model}
if [ -n "$DATASET" ]; then
  hf download "$DATASET" --repo-type dataset --local-dir /work/ds > /dev/null
  SRC=/work/ds
else
  SRC="/data/${TASKS:-tasks_v2}"
fi
mkdir -p /work/tasks
python3 - "${ENVS:-}" "$SRC" "${IMAGE_PREFIX:-SaylorTwift/tme2}" <<'EOF'
import os, re, shutil, sys
want, src, prefix = sys.argv[1].split(), sys.argv[2], sys.argv[3]
want = want or sorted(d for d in os.listdir(src) if os.path.isfile(f"{src}/{d}/task.toml"))
for m in want:
    dst = f"/work/tasks/{m}"
    shutil.copytree(f"{src}/{m}", dst)
    for d in os.listdir(f"{dst}/environment"):
        if d != "Dockerfile":
            shutil.rmtree(f"{dst}/environment/{d}")
    p = f"{dst}/task.toml"
    t = open(p).read()
    image = f'docker_image = "hf.co/spaces/{prefix}-{m.replace("_", "-")}"'
    t = re.sub(r'(?m)^docker_image = .*$', image, t) if "docker_image" in t else t.replace("[environment]\n", f"[environment]\n{image}\n")
    t = re.sub(r'(?m)^network_mode = "allowlist"\n', "", t)
    t = re.sub(r'(?ms)^allowed_hosts = \[.*?\]\n', "", t)
    open(p, "w").write(t)
print(f"{len(want)} tasks staged from {src}: {' '.join(want)}")
EOF
cd /data
if [ "$AGENT" = claude-code ]; then
  # The tasks' shared system prompt (task/system.md), appended to Claude Code's own.
  SYSTEM=()
  [ ! -f "$SRC/system.md" ] || SYSTEM=(--ak "append_system_prompt=$(cat "$SRC/system.md")")
  # job_timeout is the sandbox idle timeout: Claude Code runs as one long exec (agent timeout 4h).
  harbor run --path /work/tasks --agent claude-code -m "${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
    --ak disable_web_search=true "${SYSTEM[@]}" --ae CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
    --env hf-sandbox --ek flavor="${FLAVOR:-cpu-upgrade}" --ek job_timeout=5h \
    --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
  # Traces are kept as-is; make sure the token never landed in them.
  if grep -rlF "$CLAUDE_CODE_OAUTH_TOKEN" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
    while read -r f; do sed -i "s|$CLAUDE_CODE_OAUTH_TOKEN|<redacted>|g" "$f"; done < /tmp/leaked
    echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
  else
    echo "token scan: clean"
  fi
else
  harbor run --path /work/tasks --agent "$AGENT" --env hf-sandbox --ek flavor="${FLAVOR:-cpu-upgrade}" \
    --ek job_timeout=2h --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
fi
