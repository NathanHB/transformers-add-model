#!/bin/bash
# Run a v1 task's oracle locally, on CPU, as the in-task grader does for equivalence and fidelity:
#   bash mic/oracle_local.sh <model> [extra.patch ...]
# The task (tests/ + solution/) comes from the jobs bucket (tasks_mic_v1/<model>, cached in .cache/oracle-local/<m>/task);
# the tree is the PR's parent with solution/oracle.patch (+ solution/mic_reference_fix.patch) + the extra patches
# applied, in .cache/oracle-local/<m>/tree. Python: .cache/venvs/<m>-ref. Logs: .cache/oracle-local/<m>/logs.
# NO_MIC_FIX=1 leaves out mic_reference_fix.patch. The tree has the merged PR (+ reference_fix.patch) committed, so `git -C <tree> diff` after editing it is a reference fix.
# Tiny fixtures only: one model at a time is light (a few GB at most).
set -eu
cd "$(dirname "$0")/.."
R=$PWD; m=${1:?model}; shift
W=$R/.cache/oracle-local/$m; T=$W/task; TREE=$W/tree; LOGS=$W/logs
mkdir -p "$W"
[ -d "$T/tests" ] || hf buckets sync "hf://buckets/SaylorTwift/transformers-model-envs-jobs/tasks_mic_v1/$m" "$T" >/dev/null
parent=$(python3 -c "import json;print(json.load(open('models/$m.json'))['parent'])")
[ -d "$TREE" ] && git -C .cache/transformers worktree remove --force "$TREE"
git -C .cache/transformers worktree add -q --detach "$TREE" "$parent"
# the patches solve.sh applies, in its order: oracle.patch, the task's reference_fix.patch (build.py, from
# models/<m>.json) when there is one, committed as the base; then mic_reference_fix.patch (ours) uncommitted
for p in $(grep -o '[a-z_]*\.patch' "$T/solution/solve.sh"); do
  [ "$p" = mic_reference_fix.patch ] && continue
  git -C "$TREE" apply "$T/solution/$p" && echo "applied $p"
done
git -C "$TREE" add -A && git -C "$TREE" -c user.name=oracle -c user.email=oracle@local commit -qm "merged PR + task reference fix"
[ -f "$T/solution/mic_reference_fix.patch" ] && [ -z "${NO_MIC_FIX:-}" ] && git -C "$TREE" apply "$T/solution/mic_reference_fix.patch" && echo "applied mic_reference_fix.patch"
for p in "$@"; do p=$(cd "$(dirname "$p")" && pwd)/$(basename "$p"); git -C "$TREE" apply "$p" && echo "applied $p"; done
PY=$R/.cache/venvs/$m-ref/bin/python
source fixture-builder/env.sh  # offline, single-threaded, no CUDA (as verify.sh)
rm -rf "$LOGS"; mkdir -p "$LOGS"
echo "== equivalence"
REPO="$TREE" LOGS="$LOGS" PY="$PY" CUDA_VISIBLE_DEVICES= bash "$T/tests/mic/mic_verify.sh" 2>&1 | tail -8 || true
echo "== fidelity"
(cd "$TREE" && PYTHONPATH="$TREE/src" CUDA_VISIBLE_DEVICES= "$PY" "$T/tests/mic/fidelity_mic.py" "$T/tests" 2>&1 | tail -4) || true
