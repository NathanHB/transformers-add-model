#!/bin/bash
# HF Job: `harbor run` with a real agent (Claude Code) on the v2 envs (envs_v2/, staged in the bucket at
# /data/tasks_v2/<model>) with --env hf-sandbox. Each task runs on its private Space image
# hf.co/spaces/SaylorTwift/tme2-<model> (scripts/hf_spaces.py with ENVS=envs_v2 PREFIX=tme2), which already
# holds the original code and tools, so environment/ ships only the Dockerfile.
# Env: ENVS (space-separated; empty = all staged), JOB, CONC, FLAVOR, MODEL; secret CLAUDE_CODE_OAUTH_TOKEN.
# Trials land at /data/$JOB.
#
# hf-sandbox has no egress control: the leak check in verify.sh is the only guard.
set -eu
: "${CLAUDE_CODE_OAUTH_TOKEN:?secret missing}"
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
pip install -q "harbor[hf-sandbox]==0.24.0"
mkdir -p /work/tasks
python3 - "${ENVS:-}" <<'EOF'
import os, re, shutil, sys
want = sys.argv[1].split() or sorted(os.listdir("/data/tasks_v2"))
for m in want:
    dst = f"/work/tasks/{m}"
    shutil.copytree(f"/data/tasks_v2/{m}", dst)
    for d in os.listdir(f"{dst}/environment"):
        if d != "Dockerfile":
            shutil.rmtree(f"{dst}/environment/{d}")
    p = f"{dst}/task.toml"
    t = open(p).read()
    t = re.sub(r'(?m)^docker_image = .*$', f'docker_image = "hf.co/spaces/SaylorTwift/tme2-{m.replace("_", "-")}"', t)
    t = re.sub(r'(?m)^network_mode = "allowlist"\n', "", t)
    t = re.sub(r'(?ms)^allowed_hosts = \[.*?\]\n', "", t)
    open(p, "w").write(t)
print(f"{len(want)} tasks staged: {' '.join(want)}")
EOF
cd /data
# job_timeout is the sandbox idle timeout: Claude Code runs as one long exec (agent timeout 4h).
harbor run --path /work/tasks --agent claude-code -m "${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
  --ak disable_web_search=true --ae CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
  --env hf-sandbox --ek flavor="${FLAVOR:-cpu-upgrade}" --ek job_timeout=5h \
  --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
# Traces are kept as-is; make sure the token never landed in them.
if grep -rlF "$CLAUDE_CODE_OAUTH_TOKEN" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
  while read -r f; do sed -i "s|$CLAUDE_CODE_OAUTH_TOKEN|<redacted>|g" "$f"; done < /tmp/leaked
  echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
else
  echo "token scan: clean"
fi
