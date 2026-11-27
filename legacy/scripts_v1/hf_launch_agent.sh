#!/bin/bash
# Launch scripts/hf_harbor_agent_job.sh on HF Jobs. The Claude Code OAuth token (.claude_token)
# goes to HF Jobs as an encrypted job secret via a temporary 600 file, never on a command line.
#   scripts/hf_launch_agent.sh <job-name> [envs... | --tier hard|clean]
# CONC, FLAVOR, MODEL, PROMPTS, TASKS and TIMEOUT are passed through from the environment; JOBSCRIPT picks
# the job script in the bucket (default hf_harbor_agent_job.sh; hf_harbor_v2_job.sh for envs_v2).
set -eu
cd "$(dirname "$0")/.."
JOB=${1:?job name}; shift
TIER=""; ENVS=""
if [ "${1:-}" = "--tier" ]; then TIER=${2:?tier}; else ENVS="$*"; fi
SF=$(mktemp); trap 'rm -f "$SF"' EXIT
( umask 077; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$(tr -d '\n' < .claude_token)" > "$SF" )
hf jobs run --flavor cpu-basic --secrets-file "$SF" --secrets HF_TOKEN --timeout "${TIMEOUT:-24h}" \
  --volume hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data \
  --env JOB="$JOB" --env ENVS="$ENVS" --env TIER="$TIER" --env CONC="${CONC:-6}" \
  --env FLAVOR="${FLAVOR:-cpu-upgrade}" --env MODEL="${MODEL:-anthropic/claude-sonnet-5-5}" \
  --env PROMPTS="${PROMPTS:-}" --env TASKS="${TASKS:-tasks}" \
  --label project=transformers-model-envs --label run="$JOB" \
  -d python:3.12 bash "/data/${JOBSCRIPT:-hf_harbor_agent_job.sh}" 2>&1 | grep -o 'id=[a-f0-9]*'
