#!/bin/bash
# One HF Job: validate a shard of envs (null 0, oracle 1, auto-repair) and write results back.
#   Runs in python:3.12 with the bucket mounted at /data:
#     /data/bundle.tgz            envs/ scripts/ data/ candidates.jsonl
#     /data/shards/<SHARD>.txt    env names
#   Each env's result is copied to /data/results/<SHARD>/ as soon as it finishes
#   (validation/<m>.json, deselect/, skip_checks/, logs/<m>.tgz), so a timeout loses nothing.
set -uo pipefail
SHARD=${SHARD:?set SHARD}
# No uv cache: every env installs a different torch + deps, and a shared cache fills the job's
# 50 GB disk after ~5 envs (pod evicted). Each env's venv and worktree are already removed.
export UV_NO_CACHE=1
OUT=/data/results/${SHARD}
apt-get update -qq && apt-get install -y -qq git curl > /dev/null
pip install -q uv
mkdir -p /work "$OUT/validation" "$OUT/logs" && cd /work
tar xzf /data/bundle.tgz
git clone -q --filter=blob:none https://github.com/huggingface/transformers.git transformers
mkdir -p work/logs data/validation
mapfile -t M < <(grep -v '^\s*$' "/data/shards/${SHARD}.txt")
echo "${SHARD}: ${#M[@]} envs"

publish() {  # copy every finished env's result + logs to the bucket (idempotent)
  for f in data/validation/*.json; do
    [ -e "$f" ] || continue
    m=$(basename "$f" .json)
    [ -e "$OUT/logs/$m.tgz" ] && cmp -s "$f" "$OUT/validation/$m.json" && continue
    cp "$f" "$OUT/validation/"
    tar czf "$OUT/logs/$m.tgz" -C work/logs $(cd work/logs && ls -d "$m".* "$m"-* 2>/dev/null)
  done
  for d in deselect skip_checks; do [ -d "data/$d" ] && mkdir -p "$OUT/$d" && cp -r "data/$d/." "$OUT/$d/"; done
}
( while true; do sleep 60; publish; done ) &
WATCH=$!

python3 scripts/validate_all.py --workers "${WORKERS:-2}" "${M[@]}" | tee "$OUT/summary.log"
kill $WATCH 2>/dev/null
publish
echo "${SHARD} done: $(grep -c ' valid ' "$OUT/summary.log") valid / ${#M[@]}"
