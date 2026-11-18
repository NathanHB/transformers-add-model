#!/bin/bash
# Launch infra/job.sh (uploaded to the bucket by infra/publish.sh) on HF Jobs. The Claude Code OAuth token
# ($TOKEN_FILE, default .claude_token at the repo root) goes to HF Jobs as an encrypted job secret via a
# temporary 600 file, never on a command line.
#   infra/launch.sh <job-name> [model ...]
# ATTEMPTS (trials per task), CONC, FLAVOR, MODEL, DATASET (tasks source; empty = the bucket's $TASKS), TASKS, IMAGE_PREFIX and TIMEOUT
# are passed through from the environment.
set -eu
cd "$(dirname "$0")/.."
JOB=${1:?job name}; shift
ENVS="$*"
SF=$(mktemp); trap 'rm -f "$SF"' EXIT
( umask 077; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$(tr -d '\n' < "${TOKEN_FILE:-.claude_token}")" > "$SF" )
hf jobs run --flavor cpu-basic --secrets-file "$SF" --secrets HF_TOKEN --timeout "${TIMEOUT:-24h}" \
  --volume hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data \
  --env JOB="$JOB" --env ENVS="$ENVS" --env ATTEMPTS="${ATTEMPTS:-1}" --env CONC="${CONC:-4}" \
  --env FLAVOR="${FLAVOR:-cpu-upgrade}" --env MODEL="${MODEL:-anthropic/claude-sonnet-4-5-20250929}" \
  --env TASKS="${TASKS:-tasks_v2}" --env IMAGE_PREFIX="${IMAGE_PREFIX:-SaylorTwift/tme2}" \
  --env DATASET="${DATASET-SaylorTwift/transformers-add-model}" --env AGENT=claude-code \
  --label project=transformers-add-model --label run="$JOB" \
  -d python:3.12 bash /data/job.sh 2>&1 | grep -o 'id=[a-f0-9]*'
