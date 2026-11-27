#!/bin/bash
# Validate many envs on HF Jobs: bundle the project, split the envs into shards, upload to the
# bucket and launch one cpu-upgrade job per shard (scripts/hf_validate_job.sh).
#   scripts/hf_launch_validation.sh <models-file> <n-shards> [prefix]
# Results land in hf://buckets/$BUCKET/results/<prefix>NN/ as each env finishes;
# job ids are written to data/job_ids_<prefix>.txt.
set -u
cd "$(dirname "$0")/.."
LIST=${1:?models file}; N=${2:?number of shards}; PREFIX=${3:-s}
BUCKET=${BUCKET:-SaylorTwift/transformers-model-envs-jobs}
STAGE=$(mktemp -d)
mkdir -p "$STAGE/shards"
python3 - "$LIST" "$N" "$PREFIX" "$STAGE/shards" <<'EOF'
import sys
models = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n, prefix, out = int(sys.argv[2]), sys.argv[3], sys.argv[4]
for i in range(n):
    open(f"{out}/{prefix}{i:02d}.txt", "w").write("".join(m + "\n" for m in models[i::n]))
print(f"{len(models)} envs -> {n} shards of {len(models[0::n])}")
EOF
cp scripts/hf_validate_job.sh "$STAGE/"
tar czf "$STAGE/bundle.tgz" --exclude='.claude_token' --exclude='*.pyc' --exclude='__pycache__' \
  envs scripts data candidates.jsonl
if grep -rlqE 'sk-ant-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|gh[op]_[A-Za-z0-9]{20,}' envs scripts data candidates.jsonl; then
  echo "secret-like string in the bundle sources; refusing to upload" >&2; exit 1
fi
hf buckets sync "$STAGE" "hf://buckets/$BUCKET" > /dev/null   # no --delete: keep earlier results
IDS=data/job_ids_${PREFIX}.txt; : > "$IDS"
for f in "$STAGE"/shards/*.txt; do
  s=$(basename "$f" .txt); out="$STAGE/launch_$s.txt"
  hf jobs run --flavor "${FLAVOR:-cpu-upgrade}" --secrets HF_TOKEN --timeout "${TIMEOUT:-4h}" \
    --volume "hf://buckets/$BUCKET:/data" --env SHARD="$s" --env WORKERS="${WORKERS:-2}" \
    --label project=transformers-model-envs --label shard="$s" -d python:3.12 bash /data/hf_validate_job.sh \
    > "$out" 2>&1 &
  for _ in $(seq 1 24); do grep -q "id=" "$out" && break; sleep 5; done
  echo "$s $(grep -o 'id=[a-f0-9]*' "$out" || echo 'NO-ID')" | tee -a "$IDS"
done
