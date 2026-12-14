#!/bin/bash
# Launch infra/job.sh (uploaded to the bucket by infra/publish.sh) on HF Jobs. The Claude Code OAuth token
# ($TOKEN_FILE, default .claude_token at the repo root) goes to HF Jobs as an encrypted job secret via a
# temporary 600 file, never on a command line.
#   infra/launch.sh <job-name> [model ...]
#   AGENT=pi|pi-sr MODEL=<hub model id> TOKEN_FILE=<inference-only token file> infra/launch.sh <job-name> [model ...]
#   (pi-sr: pi plus the self-review tools, pi_self_review/)
# ATTEMPTS (trials per task), CONC, FLAVOR, MODEL, DATASET (tasks source; empty = the bucket's $TASKS), TASKS, IMAGE_OWNER and TIMEOUT
# are passed through from the environment.
set -eu
cd "$(dirname "$0")/.."  # MIC GPU copy of infra/launch.sh: runs mic/job_gpu.sh from the bucket
JOB=${1:?job name}; shift
ENVS="$*"
# Envs whose original needs a specific GPU (mic/gpu.py LAUNCH_FLAVOR, e.g. hrm_text: FA3 -> h200) go in their own job
# (<job>-<flavor>), forced to that flavor; the rest run in <job> on $FLAVOR.
if [ -z "${MIC_SPLIT:-}" ]; then  # (bash 3.2 on macOS: no associative arrays)
  MAP=$(python3 mic/gpu.py flavor $ENVS)
  D=$(echo "$MAP" | awk '$2=="default"{printf "%s ", $1}')
  [ -n "$D" ] && MIC_SPLIT=1 "$0" "$JOB" $D
  for f in $(echo "$MAP" | awk '$2!="default"{print $2}' | sort -u); do
    MIC_SPLIT=1 FLAVOR="$f" "$0" "$JOB-$f" $(echo "$MAP" | awk -v f="$f" '$2==f{printf "%s ", $1}')
  done
  exit 0
fi
SF=$(mktemp); trap 'rm -f "$SF"' EXIT
AGENT=${AGENT:-claude-code}
if [ "$AGENT" = pi ] || [ "$AGENT" = pi-sr ] || [ "$AGENT" = pi-lean ]; then  # a fine-grained token that can only call Inference Providers: the agent can read it
  ( umask 077; printf 'HF_INFERENCE_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.hf_inference_token}")" > "$SF" )
else
  ( umask 077; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.claude_token}")" > "$SF" )
fi
hf jobs run --flavor cpu-basic --secrets-file "$SF" --secrets HF_TOKEN --timeout "${TIMEOUT:-24h}" \
  --volume hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data \
  --env JOB="$JOB" --env ENVS="$ENVS" --env ATTEMPTS="${ATTEMPTS:-1}" --env CONC="${CONC:-4}" \
  --env FLAVOR="${FLAVOR:-l4x1}" --env MODEL="${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
  --env TASKS="${TASKS:-tasks_mic_gpu}" --env IMAGE_OWNER="${IMAGE_OWNER:-SaylorTwift}" \
  --env DATASET="${DATASET-}" --env AGENT="$AGENT" \
  --env HARBOR_VERSION="${HARBOR_VERSION:-}" --env IMAGE_SUFFIX="${IMAGE_SUFFIX:-}" --env EFFORT="${EFFORT:-}" --env SKILLS="${SKILLS:-}" --env IMAGE_REGISTRY="${IMAGE_REGISTRY:-}" \
  --env CTX="${CTX:-}" --env MAX_OUT="${MAX_OUT:-}" --env PI_PROVIDER="${PI_PROVIDER:-}" \
  --label project=transformers-add-model --label run="$JOB" \
  -d python:3.12 bash /data/mic/${JOB_SCRIPT:-job_gpu.sh} 2>&1 | grep -o 'id=[a-f0-9]*'
