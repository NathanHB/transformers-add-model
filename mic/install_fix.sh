#!/bin/bash
# Put transformer_models_fixes/<m>.patch into the bucket's v1 task as its oracle fix (solution/mic_reference_fix.patch, applied
# by solve.sh after the merged PR), and any extra release/ files given (tests/mic/release/<name>):
#   bash mic/install_fix.sh <model> [release_file ...]
set -eu
cd "$(dirname "$0")/.."
m=${1:?model}; shift
T=.cache/oracle-local/$m/task; D=hf://buckets/SaylorTwift/transformers-model-envs-jobs/tasks_mic_v1/$m
[ -d "$T/solution" ] || hf buckets sync "$D" "$T" >/dev/null
if [ -f transformer_models_fixes/$m.patch ]; then
  cp transformer_models_fixes/$m.patch "$T/solution/mic_reference_fix.patch"
  grep -q mic_reference_fix "$T/solution/solve.sh" || printf 'git apply "$(dirname "$0")/mic_reference_fix.patch"\n' >> "$T/solution/solve.sh"
  hf buckets cp "$T/solution/mic_reference_fix.patch" "$D/solution/mic_reference_fix.patch" >/dev/null
  hf buckets cp "$T/solution/solve.sh" "$D/solution/solve.sh" >/dev/null
  echo "$m: oracle fix installed"
fi
for f in "$@"; do
  cp "$f" "$T/tests/mic/release/"
  hf buckets cp "$f" "$D/tests/mic/release/$(basename "$f")" >/dev/null
  echo "$m: release/$(basename "$f") installed"
done
