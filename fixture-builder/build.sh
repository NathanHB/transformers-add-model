#!/bin/bash
# Build v1 tasks' MIC fixtures (the test checkpoints in the vendor's release format, with the reference's outputs on
# them) and release folders: one command, no local setup.
#
#   ./fixture-builder/build.sh <model> [<model> ...]
#
# Each model runs as one CPU HF job on its own task image, which has the original's code and venv and transformers at
# the PR's parent; fixture-builder/build_fixtures.py applies the task's oracle (+ reference fix) to get the reference
# and runs every step with the right Python. Results land in the jobs bucket at fixtures/<model>/; then
#   python3 build.py <model>     (fetches them from the bucket into .cache/mic-fx when they aren't there)
# Env: BUCKET (default SaylorTwift/transformers-model-envs-jobs), DATASET (the built tasks, default
# SaylorTwift/transformers-add-model).
set -eu
BUCKET=${BUCKET:-SaylorTwift/transformers-model-envs-jobs}
DATASET=${DATASET:-SaylorTwift/transformers-add-model}
REGISTRY=cr.hf.co/saylortwift/transformers-add-model-sandbox

if [ "${1:-}" = --in-job ]; then
  m=$2; R=/work/repo
  mkdir -p $R && cp -r /data/fixture-builder-src/. $R/
  if [ ! -d "$R/tasks/$m" ]; then  # no local build shipped: the published task
    python - "$DATASET" "$m" "$R" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], repo_type="dataset", allow_patterns=[f"{sys.argv[2]}/*"], local_dir=f"{sys.argv[3]}/tasks")
PY
  fi
  python $R/fixture-builder/build_fixtures.py "$m" $R /work/out
  rm -rf "/data/fixtures/$m" && mkdir -p /data/fixtures && cp -r /work/out "/data/fixtures/$m"
  echo "fixtures/$m: $(ls /work/out | tr '\n' ' ')"
  exit 0
fi

[ $# -gt 0 ] || { sed -n '2,12p' "$0"; exit 1; }
cd "$(dirname "$0")/.."
S=$(mktemp -d); trap 'rm -rf "$S"' EXIT
mkdir -p "$S/task-template"
cp -r fixture-builder models "$S/"; cp -r task-template/tests "$S/task-template/"
for m in "$@"; do  # the local build of each task when there is one (without its old fixtures), else the dataset's
  if [ -d "tasks/$m" ]; then
    mkdir -p "$S/tasks" && cp -r "tasks/$m" "$S/tasks/$m" && rm -rf "$S/tasks/$m/tests/mic/fx" "$S/tasks/$m/tests/mic/release"
  fi
done
find "$S" -name __pycache__ -type d -prune -exec rm -rf {} +
hf buckets sync "$S" "hf://buckets/$BUCKET/fixture-builder-src" --delete >/dev/null
for m in "$@"; do
  tag=${m//_/-}  # GPU tasks (a "gpu" section in the spec) have their image tagged <model>-gpu
  python3 -c "import json,sys; sys.exit(0 if 'gpu' in json.load(open('models/$m.json')) else 1)" && tag="$tag-gpu"
  id=$(hf jobs run --flavor cpu-upgrade --secrets HF_TOKEN --timeout 2h --volume "hf://buckets/$BUCKET:/data" \
    --env DATASET="$DATASET" --label project=transformers-add-model --label run="fixtures-$m" \
    -d "$REGISTRY:$tag" bash /data/fixture-builder-src/fixture-builder/build.sh --in-job "$m" 2>&1 | grep -o 'id=[a-f0-9]*')
  echo "$m ($REGISTRY:$tag): $id"
done
