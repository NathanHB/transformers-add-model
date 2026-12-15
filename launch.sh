#!/bin/bash
# Run an agent on the v1 tasks on HF Jobs (Harbor, hf-sandbox) and check on the runs. One script:
#
#   ./launch.sh run <job-name> [model ...]     launch (default: all 27 tasks); trials land in the jobs bucket at <job-name>/
#   ./launch.sh status <job-name> ...          reward and failure per task of finished trials
#
# run, from your machine: uploads this script (and, for AGENT=pi-sr, pi_self_review/ + task-template/tools) to the jobs bucket,
# then starts one HF job per sandbox flavor: CPU tasks on cpu-upgrade, GPU tasks on rtx-pro-6000 (or the GPU their
# original needs, models/<m>.json "gpu.flavor"), each job named <job-name>[-<flavor>]. Inside the job the same script runs
# with --in-job.
#
# Env (all optional):
#   AGENT     pi (default) | pi-sr (pi + the self-review tools) | claude-code | oracle | nop
#   MODEL     Hub model id for pi/pi-sr (default moonshotai/Kimi-K3.1-Pro); Claude model for claude-code
#   CTX MAX_OUT EFFORT  pi: context window, output cap, reasoning effort (default 1048576, 128000, max)
#   SKILLS    Agent Skills to install for pi: folders of the bucket's mic/skills/ (e.g. transformers-lean-port)
#   ATTEMPTS  trials per task (1)     CONC  concurrent trials per job (CPU 7, GPU 15)
#   DATASET   tasks (default SaylorTwift/transformers-add-model); TASKS=<bucket folder> takes them from the bucket instead
#   TOKEN_FILE  for pi: an inference-only HF token file (default .hf_inference_token); for claude-code: .claude_token
#   BUCKET    jobs bucket (default SaylorTwift/transformers-model-envs-jobs)
# Tasks hold the oracle and the hidden verifier: the bucket and the dataset must stay private.
set -eu
BUCKET=${BUCKET:-SaylorTwift/transformers-model-envs-jobs}
REGISTRY=cr.hf.co/saylortwift/transformers-add-model-sandbox     # huggingface.co/containers/SaylorTwift/transformers-add-model-sandbox
AGENT=${AGENT:-pi}

# ------------------------------------------------------------------ status
if [ "${1:-}" = status ]; then
  shift
  D=$(mktemp -d)
  for J in "$@"; do
    hf buckets sync "hf://buckets/$BUCKET/$J" "$D/$J" --include "*/result.json" >/dev/null 2>&1 || true
    python3 - "$D/$J" "$J" <<'PY'
import glob, json, os, sys
d, job = sys.argv[1], sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(d, "*__*", "result.json"))):
    x = json.load(open(p))
    v = ((x.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    e = (x.get("exception_info") or {}).get("exception_type") or ""
    rows.append((os.path.basename(os.path.dirname(p)).split("__")[0], v, e))
print(f"{job}: {len(rows)} finished, {sum(v == 1.0 for _, v, _ in rows)} passed")
for m, v, e in rows:
    print(f"  {m:16} {v if v is not None else '-':>4} {e}")
PY
  done
  exit 0
fi

# ------------------------------------------------------------------ run, from your machine
if [ "${1:-}" = run ]; then
  shift
  JOB=${1:?usage: ./launch.sh run <job-name> [model ...]}; shift
  cd "$(dirname "$0")"
  TASKS_WANTED=${*:-$(ls models | sed -n 's/\.json$//p')}
  # per task, from its spec: the sandbox flavor (CPU tasks: cpu-upgrade; GPU tasks: "gpu.flavor", default rtx-pro-6000)
  flavor() { python3 -c "import json,sys; g=json.load(open('models/'+sys.argv[1]+'.json')).get('gpu')
print('cpu-upgrade' if g is None else g.get('flavor', 'rtx-pro-6000'))" "$1"; }
  hf buckets cp launch.sh "hf://buckets/$BUCKET/launch.sh" >/dev/null
  if [ "$AGENT" = pi-sr ]; then  # the pi-sr harness: agent class, pi extension, and the checker it uploads to each sandbox
    hf buckets sync pi_self_review "hf://buckets/$BUCKET/harness" --delete --exclude "__pycache__/*" >/dev/null
    hf buckets sync task-template/tools/self_review "hf://buckets/$BUCKET/harness/tools/self_review" --delete \
      --exclude "__pycache__/*" --exclude "tests/*" --exclude ".cache/*" >/dev/null
    hf buckets cp task-template/tools/parity/parity.sh "hf://buckets/$BUCKET/harness/tools/parity/parity.sh" >/dev/null
  fi
  SF=$(mktemp); trap 'rm -f "$SF"' EXIT  # the token goes to HF Jobs as an encrypted secret, never on a command line
  if [ "$AGENT" = claude-code ]; then
    ( umask 077; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.claude_token}")" > "$SF" )
  else
    ( umask 077; printf 'HF_INFERENCE_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.hf_inference_token}")" > "$SF" )
  fi
  # group the tasks by sandbox flavor
  declare -a GROUPS_F=() GROUPS_T=()
  add() { local i; for i in "${!GROUPS_F[@]}"; do [ "${GROUPS_F[$i]}" = "$1" ] && { GROUPS_T[$i]+=" $2"; return; }; done
          GROUPS_F+=("$1"); GROUPS_T+=("$2"); }
  for m in $TASKS_WANTED; do
    add "$(flavor "$m")" "$m"
  done
  for i in "${!GROUPS_F[@]}"; do
    f=${GROUPS_F[$i]}; name=$JOB; [ ${#GROUPS_F[@]} -gt 1 ] && name="$JOB-$f"
    conc=${CONC:-$([ "$f" = cpu-upgrade ] && echo 7 || echo 15)}
    id=$(hf jobs run --flavor cpu-basic --secrets-file "$SF" --secrets HF_TOKEN --timeout 24h \
      --volume "hf://buckets/$BUCKET:/data" \
      --env JOB="$name" --env ENVS="${GROUPS_T[$i]}" --env FLAVOR="$f" \
      --env IMAGE_GPU="$([ "$f" = cpu-upgrade ] && echo 0 || echo 1)" --env CONC="$conc" --env AGENT="$AGENT" \
      --env MODEL="${MODEL:-}" --env ATTEMPTS="${ATTEMPTS:-1}" --env DATASET="${DATASET-SaylorTwift/transformers-add-model}" \
      --env TASKS="${TASKS:-}" --env SKILLS="${SKILLS:-}" --env CTX="${CTX:-1048576}" --env MAX_OUT="${MAX_OUT:-128000}" \
      --env EFFORT="${EFFORT:-max}" --label project=transformers-add-model --label run="$name" \
      -d python:3.12 bash /data/launch.sh --in-job 2>&1 | grep -o 'id=[a-f0-9]*')
    echo "$name ($f):${GROUPS_T[$i]}  $id"
  done
  exit 0
fi

[ "${1:-}" = --in-job ] || { sed -n '2,23p' "$0"; exit 1; }

# ------------------------------------------------------------------ inside the HF job
[ "$AGENT" != claude-code ] || : "${CLAUDE_CODE_OAUTH_TOKEN:?secret missing}"
case "$AGENT" in pi|pi-sr) : "${HF_INFERENCE_TOKEN:?secret missing}";; esac
apt-get update -qq && apt-get install -y -qq git git-lfs > /dev/null
pip install -q "harbor[hf-sandbox]==0.27.0" "huggingface_hub>=2.7.0"
python3 - <<'PATCH'
# 1. huggingface_hub >= 2.7 runs dedicated-sandbox commands unprivileged (uid >= 20000) on our root-owned images: its
#    sandbox start script still runs as root, so prepare the image there. `/` and `/opt` become sticky world-writable
#    (like /tmp): harbor creates /logs, /tests, /runtime... as the sandbox user and owns them (its tar uploads set the
#    target folder's mode, which only the owner may do). /app (the repository the agent edits) becomes writable.
import huggingface_hub._sandbox as s
src = open(s.__file__).read()
prep = r"""chmod 1777 / /opt 2>/dev/null || true
[ -d /app ] && chmod -R a+rwX /app 2>/dev/null || true
[ -d /root ] && chmod a+rx /root && mkdir -p /root/.cache && chmod -R a+rwX /root/.cache 2>/dev/null || true
git config --system --add safe.directory '*' 2>/dev/null || true
"""
anchor = '_BOOTSTRAP_DOWNLOAD = """\\\nset -e\n'
assert src.count(anchor) == 1, "huggingface_hub._sandbox changed: root-prep patch not applied"
open(s.__file__, "w").write(src.replace(anchor, '_BOOTSTRAP_DOWNLOAD = """\\\n' + prep + "set -e\n"))
# 2. a GPU sandbox waits for a free GPU first (3-15 min): give sandbox creation SBX_START_TIMEOUT seconds (1800)
import os, harbor.environments.hf_sandbox as h
src = open(h.__file__).read()
old = "idle_timeout=self._idle_timeout,\n"
assert src.count(old) == 1, "harbor hf_sandbox changed: start_timeout patch not applied"
open(h.__file__, "w").write(src.replace(old, old + f"            start_timeout={float(os.environ.get('SBX_START_TIMEOUT', 1800))},\n"))
print("sandbox patches applied")
PATCH
# tasks: the dataset (default), or a bucket folder (TASKS); environment/ keeps only the Dockerfile (the image has the rest)
if [ -n "${TASKS:-}" ]; then SRC="/data/$TASKS"
else hf download "${DATASET:?}" --repo-type dataset --local-dir /work/ds > /dev/null; SRC=/work/ds; fi
mkdir -p /work/tasks
python3 - "${ENVS:?}" "$SRC" "$REGISTRY" "${IMAGE_GPU:?}" <<'EOF'
import os, re, shutil, sys
want, src, registry, gpu = sys.argv[1].split(), sys.argv[2], sys.argv[3], sys.argv[4] == "1"  # one flavor per job
for m in want:
    dst = f"/work/tasks/{m}"
    shutil.copytree(f"{src}/{m}", dst)
    for d in os.listdir(f"{dst}/environment"):
        if d != "Dockerfile":
            q = f"{dst}/environment/{d}"
            shutil.rmtree(q) if os.path.isdir(q) else os.remove(q)
    p = f"{dst}/task.toml"
    t = open(p).read()
    image = f'docker_image = "{registry}:{m.replace("_", "-")}{"-gpu" if gpu else ""}"'
    # the dataset's tasks name their image already (build.py); older task folders (TASKS=...) get it here
    t = re.sub(r'(?m)^docker_image = .*$', image, t) if "docker_image" in t else t.replace("[environment]\n", f"[environment]\n{image}\n")
    t = re.sub(r'(?m)^gpus = [1-9][0-9]*$', "gpus = 0", t)  # hf-sandbox can't allocate GPUs: the job's flavor has the GPU
    t = re.sub(r'(?m)^network_mode = "allowlist"\n', "", t)  # hf-sandbox has no egress control: verify.sh's leak check guards
    t = re.sub(r'(?ms)^allowed_hosts = \[.*?\]\n', "", t)
    open(p, "w").write(t)
print(f"{len(want)} tasks staged from {src}: {' '.join(want)}")
EOF
cd /data
COMMON=(--env hf-sandbox --ek flavor="$FLAVOR" --ek job_timeout=7h --n-attempts "${ATTEMPTS:-1}" --max-retries 2
        --job-name "${JOB:?}" --jobs-dir . --n-concurrent "${CONC:-4}" -y)
for e in RemoteProtocolError ReadError ConnectError SandboxError; do COMMON+=(--retry-include "$e"); done  # sandbox drops only
case "$AGENT" in
  claude-code)
    SECRET=$CLAUDE_CODE_OAUTH_TOKEN
    harbor run --path /work/tasks --agent claude-code -m "${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
      --ak disable_web_search=true --ae CLAUDE_CODE_OAUTH_TOKEN="$SECRET" "${COMMON[@]}" || echo "harbor exited $?" ;;
  pi|pi-sr)
    SECRET=$HF_INFERENCE_TOKEN
    A=(--agent pi)
    if [ "$AGENT" = pi-sr ]; then
      cp -r /data/harness /work/harness
      export PYTHONPATH=/work/harness${PYTHONPATH:+:$PYTHONPATH} SELF_REVIEW_TOOLS=/work/harness/tools TASKS_DIR=/work/tasks
      A=(--agent-import-path pi_sr:PiSelfReview)
    fi
    for s in ${SKILLS:-}; do mkdir -p /work/skills && cp -r "/data/mic/skills/$s" /work/skills/ && A+=(--skill "/work/skills/$s"); done
    # pi calls the model through the HF router as an OpenAI endpoint; it must be told the context window and output
    # cap of models outside its catalog, or its compaction fails early and ends the run
    harbor run --path /work/tasks "${A[@]}" -m "openai/${MODEL:-moonshotai/Kimi-K3.1-Pro}" --ak model_api=openai-completions \
      --ak context_window="$CTX" --ak max_output_tokens="$MAX_OUT" --ak reasoning_effort="$EFFORT" \
      --ae OPENAI_API_KEY="$SECRET" --ae OPENAI_BASE_URL=https://router.huggingface.co/v1 "${COMMON[@]}" || echo "harbor exited $?" ;;
  *)
    SECRET=""
    harbor run --path /work/tasks --agent "$AGENT" "${COMMON[@]}" || echo "harbor exited $?" ;;
esac
# the agent's token must never stay in the saved traces
if [ -n "$SECRET" ] && grep -rlF "$SECRET" "/data/$JOB" > /tmp/leaked 2>/dev/null; then
  while read -r f; do sed -i "s|$SECRET|<redacted>|g" "$f"; done < /tmp/leaked
  echo "TOKEN FOUND AND REDACTED IN $(wc -l < /tmp/leaked) FILES"
else
  echo "token scan: clean"
fi
