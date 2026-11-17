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
