#!/bin/bash
# HF Job: `harbor run --agent oracle` over the published dataset with --env hf-sandbox.
# Env: ENVS (space-separated, empty = all), JOB (job name), CONC (concurrency), FLAVOR (sandbox),
# TASKS (dataset folder: tasks | tasks_paper), AGENT (oracle | nop: the null run).
# Run with the bucket mounted at /data; trials land flat at /data/$JOB.
#
# Two run-time patches to each task.toml (the published dataset is unchanged):
# - docker_image -> the env's private Docker Space (scripts/hf_spaces.py), since hf-sandbox
#   can't build a Dockerfile;
# - the agent-phase network allowlist is dropped: hf-sandbox has no egress control and
#   refuses it. Harmless for the oracle, which never touches the network.
set -eu
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
pip install -q "harbor[hf-sandbox]==0.24.0"
hf download SaylorTwift/transformers-model-envs --type dataset --local-dir /work/ds > /dev/null
mkdir -p /work/tasks
python3 - "${ENVS:-}" "${TASKS:-tasks}" <<'EOF'
import os, re, shutil, sys
tasks = sys.argv[2]
want = sys.argv[1].split() or sorted(os.listdir(f"/work/ds/{tasks}"))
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
print(f"{len(want)} tasks staged")
EOF
cd /data
harbor run --path /work/tasks --agent "${AGENT:-oracle}" --env hf-sandbox \
  --ek flavor="${FLAVOR:-cpu-upgrade}" --ek job_timeout=1h \
  --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-3}" -y
