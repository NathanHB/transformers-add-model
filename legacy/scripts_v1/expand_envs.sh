#!/bin/bash
# New candidates -> validated envs, unattended.
#   scripts/expand_envs.sh [models-file]      (default: data/todo_models.txt; envs already built)
# Contract notes and checkpoints in parallel, then fidelity validation, a rebuild with both,
# and batch null/oracle validation (data/validation/<model>.json).
set -u
cd "$(dirname "$0")/.."
M=(); while read -r m; do [ -n "$m" ] && M+=("$m"); done < "${1:-data/todo_models.txt}"
L=work/logs; t0=$SECONDS
echo "${#M[@]} envs"
python3 scripts/mine_contracts.py "${M[@]}" > $L/contracts-batch.log 2>&1 &
uv run -q --no-project --with huggingface_hub python scripts/fetch_checkpoints.py "${M[@]}" > $L/checkpoints-batch.log 2>&1
wait
echo "[$((SECONDS - t0))s] contracts: $(grep -c ' notes$' $L/contracts-batch.log) with notes," \
     "$(grep -c 'no contract' $L/contracts-batch.log) without, $(grep -c ERROR $L/contracts-batch.log) errors;" \
     "checkpoints found: $(grep -E '^[a-z0-9_]+: ' $L/checkpoints-batch.log | grep -vc 'NO CHECKPOINT')"
python3 scripts/validate_fidelity.py "${M[@]}" > $L/fidelity-batch.log 2>&1
echo "[$((SECONDS - t0))s] fidelity enabled: $(grep -cE '^\S+ +ok ' $L/fidelity-batch.log)"
python3 scripts/build_envs.py "${M[@]}" > $L/rebuild-batch.log 2>&1
echo "[$((SECONDS - t0))s] rebuilt: $(grep -c ^built $L/rebuild-batch.log)"
python3 scripts/validate_all.py --workers "${WORKERS:-4}" "${M[@]}" > $L/validate-batch.log 2>&1
echo "[$((SECONDS - t0))s] valid: $(grep -c ' valid ' $L/validate-batch.log) / $(grep -c '' $L/validate-batch.log)"
