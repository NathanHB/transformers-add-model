#!/bin/bash
# Stage built tasks and the job script in the (private) jobs bucket, for infra/launch.sh.
#   infra/publish.sh [model ...]     (default: every task in tasks/)
# Tasks hold the oracle and the hidden verifier: the bucket must stay private.
set -eu
cd "$(dirname "$0")/.."
BUCKET=${BUCKET:-SaylorTwift/transformers-model-envs-jobs}
TASKS=${TASKS:-tasks_v2}
MODELS=${*:-$(ls tasks)}
for m in $MODELS; do
  hf buckets sync "tasks/$m" "hf://buckets/$BUCKET/$TASKS/$m" --delete
  echo "$m -> hf://buckets/$BUCKET/$TASKS/$m"
done
hf buckets cp infra/job.sh "hf://buckets/$BUCKET/job.sh"
# The pi-sr harness: the agent class, the pi extension, and the checker it uploads into each sandbox.
hf buckets sync pi_self_review "hf://buckets/$BUCKET/harness" --delete --exclude "__pycache__/*"
hf buckets sync task/tools/self_review "hf://buckets/$BUCKET/harness/tools/self_review" --delete \
  --exclude "__pycache__/*" --exclude "tests/*" --exclude ".cache/*"
hf buckets cp task/tools/parity/parity.sh "hf://buckets/$BUCKET/harness/tools/parity/parity.sh"
