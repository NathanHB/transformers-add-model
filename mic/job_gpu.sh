#!/bin/bash
# MIC GPU copy of infra/job.sh (mic/launch_gpu.sh): same, but each task runs on hf.co/spaces/$IMAGE_OWNER/<model>-sandbox-gpu
# (mic/gpu.py) and FLAVOR defaults to l4x1.
# HF Job: `harbor run` on the tasks with --env hf-sandbox; trials land at /data/$JOB (the jobs bucket).
# Tasks come from the dataset $DATASET (default) or, with DATASET empty, from the bucket at /data/$TASKS.
# Each task runs on its image in the Hub container registry (huggingface.co/containers/SaylorTwift/transformers-add-model-sandbox), which
# already holds the original code and tools, so environment/ ships only the Dockerfile.
# Env: AGENT (claude-code | pi | pi-sr | oracle | nop; pi-sr = pi plus the self-review tools from /data/harness), ENVS (space-separated; empty = all), ATTEMPTS (trials per task), JOB, CONC, FLAVOR, MODEL,
# DATASET, TASKS, IMAGE_OWNER; secret HF_TOKEN, CLAUDE_CODE_OAUTH_TOKEN for claude-code, and for pi
# HF_INFERENCE_TOKEN: a fine-grained token that can only call Inference Providers (pi runs in the sandbox,
# so the agent can read it). pi calls MODEL (a Hub model id) through router.huggingface.co.
#
# Trials lost to the sandbox connection (RemoteProtocolError and the like) are retried from scratch, RETRIES times
# (default 2); real failures (agent/verifier timeouts) aren't.
# hf-sandbox has no egress control (the task's network allowlist is dropped): the leak check in
# verify.sh is the only guard.
set -eu
AGENT=${AGENT:-claude-code}
[ "$AGENT" != claude-code ] || : "${CLAUDE_CODE_OAUTH_TOKEN:?secret missing}"
case "$AGENT" in pi|pi-sr|pi-lean) : "${HF_INFERENCE_TOKEN:?secret missing}";; esac
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
# HARBOR_VERSION: 0.24.0 by default; >= 0.27 is needed to pass pi a context window / output cap (CTX, MAX_OUT)
pip install -q "harbor[hf-sandbox]==${HARBOR_VERSION:-0.24.0}" "huggingface_hub>=2.7.0"
# huggingface_hub >= 2.7 runs dedicated-sandbox commands unprivileged: prepare the image as root in the sandbox start
# script (harbor's folders, a writable /app, git safe.directory), mic/harness/sbx_root_prep.py
python3 /data/mic/harness/sbx_root_prep.py
# Harbor 0.24 creates sandboxes with huggingface_hub's default start_timeout (120s); a GPU sandbox waits for a free
# GPU first (SCHEDULING), 3-15 min in practice. Give it SBX_START_TIMEOUT seconds (default 1800).
python3 - <<'PATCH'
import os, harbor.environments.hf_sandbox as h
p = h.__file__; s = open(p).read()
old = "idle_timeout=self._idle_timeout,\n"
assert s.count(old) == 1, "harbor hf_sandbox changed: start_timeout patch not applied"
s = s.replace(old, old + f"            start_timeout={float(os.environ.get('SBX_START_TIMEOUT', 1800))},\n")
open(p, "w").write(s); print("hf_sandbox: start_timeout patched")
PATCH
DATASET=${DATASET-SaylorTwift/transformers-add-model}
if [ -n "$DATASET" ]; then
  hf download "$DATASET" --repo-type dataset --local-dir /work/ds > /dev/null
  SRC=/work/ds
else
  SRC="/data/${TASKS:-tasks_v2}"
fi
mkdir -p /work/tasks
# IMAGE_REGISTRY (e.g. cr.hf.co/saylortwift/transformers-add-model-sandbox): take the images from that container repo,
# tagged <model> (CPU) and <model>-gpu, instead of the Space images.
python3 - "${ENVS:-}" "$SRC" "${IMAGE_OWNER:-SaylorTwift}" "${IMAGE_SUFFIX:--sandbox-gpu}" "${IMAGE_REGISTRY:-}" <<'EOF'
import os, re, shutil, sys
want, src, owner, suffix, registry = sys.argv[1].split(), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]  # suffix -sandbox: CPU tasks
want = want or sorted(d for d in os.listdir(src) if os.path.isfile(f"{src}/{d}/task.toml"))
for m in want:
    dst = f"/work/tasks/{m}"
    shutil.copytree(f"{src}/{m}", dst)
    for d in os.listdir(f"{dst}/environment"):
        if d != "Dockerfile":
            q = f"{dst}/environment/{d}"
            shutil.rmtree(q) if os.path.isdir(q) else os.remove(q)
    p = f"{dst}/task.toml"
    t = open(p).read()
    name = m.replace("_", "-")
    image = (f'docker_image = "{registry}:{name}{"-gpu" if suffix.endswith("-gpu") else ""}"' if registry else
             f'docker_image = "hf.co/spaces/{owner}/{name}{suffix}"')
    t = re.sub(r'(?m)^docker_image = .*$', image, t) if "docker_image" in t else t.replace("[environment]\n", f"[environment]\n{image}\n")
    t = re.sub(r'(?m)^network_mode = "allowlist"\n', "", t)
    t = re.sub(r'(?ms)^allowed_hosts = \[.*?\]\n', "", t)
    open(p, "w").write(t)
print(f"{len(want)} tasks staged from {src}: {' '.join(want)}")
EOF
cd /data
RETRY=(--max-retries "${RETRIES:-2}")
for e in ${RETRY_ON:-RemoteProtocolError ReadError ConnectError SandboxError}; do RETRY+=(--retry-include "$e"); done
if [ "$AGENT" = claude-code ]; then
  # job_timeout is the sandbox idle timeout: Claude Code runs as one long exec (agent timeout 4h).
  harbor run --path /work/tasks --agent claude-code -m "${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
    --ak disable_web_search=true --ae CLAUDE_CODE_OAUTH_TOKEN="$CLAUDE_CODE_OAUTH_TOKEN" \
    --env hf-sandbox --ek flavor="${FLAVOR:-l4x1}" --ek job_timeout=7h \
    --n-attempts "${ATTEMPTS:-1}" "${RETRY[@]}" --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
  # Traces are kept as-is; make sure the token never landed in them.
  if grep -rlF "$CLAUDE_CODE_OAUTH_TOKEN" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
    while read -r f; do sed -i "s|$CLAUDE_CODE_OAUTH_TOKEN|<redacted>|g" "$f"; done < /tmp/leaked
    echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
  else
    echo "token scan: clean"
  fi
elif [ "$AGENT" = pi ] || [ "$AGENT" = pi-sr ] || [ "$AGENT" = pi-lean ]; then
  # pi only knows context window and output cap for models in its own catalog; for the others set them (CTX: the
  # model's smallest provider context window), or its compaction fails early and ends the run.
  PIK=()
  [ -n "${CTX:-}" ] && PIK+=(--ak context_window="$CTX")
  [ -n "${MAX_OUT:-}" ] && PIK+=(--ak max_output_tokens="$MAX_OUT")
  [ -n "${EFFORT:-}" ] && PIK+=(--ak reasoning_effort="$EFFORT")  # reasoning models: pi then knows it thinks
  # SKILLS: Agent Skills (folders of /data/mic/skills, i.e. mic/skills/) installed for pi (Harbor >= 0.27: --skill)
  SK=()
  for s in ${SKILLS:-}; do
    mkdir -p /work/skills && cp -r "/data/mic/skills/$s" "/work/skills/$s" && SK+=(--skill "/work/skills/$s") || { echo "no skill $s"; exit 1; }
  done
  [ ${#SK[@]} -gt 0 ] && echo "skills: ${SKILLS}"
  # PI_PROVIDER=huggingface: pi's built-in Hugging Face provider, which knows its catalog models' context window and
  # output cap (Harbor 0.24 can't pass CTX/MAX_OUT for a custom endpoint; 0.27 can). Otherwise: the router as an
  # OpenAI endpoint.
  if [ "${PI_PROVIDER:-}" = huggingface ]; then
    PIM=(-m "huggingface/${MODEL:?Hub model id}" --ae HF_TOKEN="$HF_INFERENCE_TOKEN")
  else
    PIM=(-m "openai/${MODEL:?Hub model id}" --ak model_api=openai-completions ${PIK[@]+"${PIK[@]}"}
         --ae OPENAI_API_KEY="$HF_INFERENCE_TOKEN" --ae OPENAI_BASE_URL=https://router.huggingface.co/v1)
  fi
  # pi-sr: harbor's pi plus a pi extension with the self-review tools (custom_harness/pi_sr.py), same tasks.
  AGENTARG=(--agent pi)
  if [ "$AGENT" = pi-lean ]; then  # pi + the lean-port review gate (mic/harness/), with the SKILLS installed
    cp -r /data/mic/harness /work/mic-harness
    export PYTHONPATH=/work/mic-harness${PYTHONPATH:+:$PYTHONPATH} TASKS_DIR=/work/tasks
    AGENTARG=(--agent-import-path pi_lean:PiLeanGate)
    SK=()  # pi_lean installs the skill itself (harbor's --skill upload to /runtime is refused by the sandboxes)
  elif [ "$AGENT" = pi-sr ]; then
    cp -r /data/harness /work/harness
    export PYTHONPATH=/work/harness${PYTHONPATH:+:$PYTHONPATH} SELF_REVIEW_TOOLS=/work/harness/tools TASKS_DIR=/work/tasks
    AGENTARG=(--agent-import-path pi_sr:PiSelfReview)
  fi
  harbor run --path /work/tasks "${AGENTARG[@]}" "${PIM[@]}" ${SK[@]+"${SK[@]}"} \
    --env hf-sandbox --ek flavor="${FLAVOR:-l4x1}" --ek job_timeout=7h \
    --n-attempts "${ATTEMPTS:-1}" "${RETRY[@]}" --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
  if grep -rlF "$HF_INFERENCE_TOKEN" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
    while read -r f; do sed -i "s|$HF_INFERENCE_TOKEN|<redacted>|g" "$f"; done < /tmp/leaked
    echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
  else
    echo "token scan: clean"
  fi
else
  harbor run --path /work/tasks --agent "$AGENT" --env hf-sandbox --ek flavor="${FLAVOR:-l4x1}" \
    --ek job_timeout=2h --n-attempts "${ATTEMPTS:-1}" "${RETRY[@]}" --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y || echo "harbor exited $?"
fi
