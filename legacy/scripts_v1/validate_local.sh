#!/bin/bash
# Docker-free sanity check of one env, in a uv venv on a git worktree:
# null (parent commit + PR tests only) must score 0, oracle (PR diff applied) must score 1.
#   [CLEAN=1] scripts/validate_local.sh jais2    (CLEAN=1 removes the worktree + venv afterwards)
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD M=$1 E=$PWD/envs/$1 W=$PWD/work/$1
read -r _ MERGE PARENT < <(grep "^$M " data/picked.txt)
# Resolve deps as of the merge date: today's torch can break old conftest.py.
DATE=$(python3 -c "import json;print(json.load(open('envs/$M/metadata.json'))['merged_at'])")

[ -d "$W" ] || git -C transformers worktree add -q --detach "$W" "$PARENT"
if [ ! -x "$W/.venv/bin/python" ]; then
  (cd "$W" && uv venv -q -p 3.12 .venv \
     && uv pip install -q -p .venv/bin/python --exclude-newer "$DATE" torch torchvision -e ".[testing,vision]" ruff libcst pytest-timeout)
  # Optional test deps, one at a time and best effort: an old pin that can't resolve on this
  # Python (e.g. librosa -> numba -> llvmlite) must not break the whole install.
  for p in accelerate scipy timm sentencepiece protobuf tiktoken librosa soundfile av num2words; do
    uv pip install -q -p "$W/.venv/bin/python" --exclude-newer "$DATE" "$p" 2>/dev/null || echo "optional dep $p skipped"
  done
fi
reset() { git -C "$W" checkout -q "$PARENT" -- . && git -C "$W" reset -q --hard "$PARENT" && git -C "$W" clean -fdq -e .venv; }
verify() { rm -rf "$ROOT/work/logs/$M-$1";  REPO=$W MODEL=$M PYTHON=$W/.venv/bin/python LOGS=$ROOT/work/logs/$M-$1 bash "$E/tests/verify.sh"; }

reset
echo "### $M null (parent + tests only)"; t0=$SECONDS; verify null; echo "null wall=$((SECONDS - t0))s"
reset
(cd "$W" && git apply "$E/solution/oracle.patch")
echo "### $M oracle (PR diff applied)"; t0=$SECONDS; verify oracle; echo "oracle wall=$((SECONDS - t0))s"
git -C "$W" add -A . && [ "$(git -C "$W" write-tree)" = "$(git -C transformers rev-parse "$MERGE^{tree}")" ] \
  && echo "oracle tree == merge commit tree" || echo "WARNING: oracle tree differs from merge commit"
echo "null=$(cat work/logs/$M-null/reward.txt) oracle=$(cat work/logs/$M-oracle/reward.txt)"
reset
[ "${CLEAN:-0}" = 1 ] && git -C transformers worktree remove --force "$W"
