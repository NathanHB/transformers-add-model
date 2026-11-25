#!/bin/bash
# Launch infra/job.sh (uploaded to the bucket by infra/publish.sh) on HF Jobs. The Claude Code OAuth token
# ($TOKEN_FILE, default .claude_token at the repo root) goes to HF Jobs as an encrypted job secret via a
# temporary 600 file, never on a command line.
#   infra/launch.sh <job-name> [model ...]
#   AGENT=pi|pi-sr MODEL=<hub model id> TOKEN_FILE=<inference-only token file> infra/launch.sh <job-name> [model ...]
#   (pi-sr: pi plus the self-review tools, infra/harness/)
# ATTEMPTS (trials per task), CONC, FLAVOR, MODEL, DATASET (tasks source; empty = the bucket's $TASKS), TASKS, IMAGE_PREFIX and TIMEOUT
# are passed through from the environment.
set -eu
cd "$(dirname "$0")/.."
JOB=${1:?job name}; shift
ENVS="$*"
SF=$(mktemp); trap 'rm -f "$SF"' EXIT
AGENT=${AGENT:-claude-code}
if [ "$AGENT" = pi ] || [ "$AGENT" = pi-sr ]; then  # a fine-grained token that can only call Inference Providers: the agent can read it
  ( umask 077; printf 'HF_INFERENCE_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.hf_inference_token}")" > "$SF" )
else
  ( umask 077; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.claude_token}")" > "$SF" )
fi
hf jobs run --flavor cpu-basic --secrets-file "$SF" --secrets HF_TOKEN --timeout "${TIMEOUT:-24h}" \
  --volume hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data \
  --env JOB="$JOB" --env ENVS="$ENVS" --env ATTEMPTS="${ATTEMPTS:-1}" --env CONC="${CONC:-4}" \
  --env FLAVOR="${FLAVOR:-cpu-upgrade}" --env MODEL="${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
  --env TASKS="${TASKS:-tasks_v2}" --env IMAGE_PREFIX="${IMAGE_PREFIX:-SaylorTwift/tme2}" \
  --env DATASET="${DATASET-SaylorTwift/transformers-add-model}" --env AGENT="$AGENT" \
  --env CTX="${CTX:-}" --env MAX_OUT="${MAX_OUT:-}" --env PI_PROVIDER="${PI_PROVIDER:-}" \
  --label project=transformers-add-model --label run="$JOB" \
  -d python:3.12 bash /data/job.sh 2>&1 | grep -o 'id=[a-f0-9]*'
