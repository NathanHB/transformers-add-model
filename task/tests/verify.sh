#!/bin/bash
# Reward for an "add <model> to transformers" task. Everything model-specific is in env.json next to it.
#   [REPO=/app/transformers] [LOGS=/logs/verifier] [PYTHON=python] bash verify.sh
# Graded (all must pass): the repo checks on the modular file, the existing auto mappings unchanged, the model built from the real
# checkpoint's config.json through the top-level `transformers` names (meta device, parameter total),
# existing models' tests where the PR changed shared code, logprob equivalence with the reference
# implementation (grade.py), and the leak check. Reported only: the first module
# whose output differs from the reference's (equivalence.json).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-/app/transformers}"
LOGS="${LOGS:-/logs/verifier}"
PY="${PYTHON:-python}"
# A value of env.json: a string, or a list one item per line (repo_checks: "name<TAB>command" lines).
spec() { "$PY" -c 'import json, sys
v = json.load(open(sys.argv[1])).get(sys.argv[2], "")
v = [f"{k}\t{c}" for k, c in v.items()] if isinstance(v, dict) else v
print("\n".join(v) if isinstance(v, list) else v)' "$HERE/env.json" "$1"; }
MODEL=$(spec model); PARENT=$(spec parent); MERGE=$(spec merge)
mkdir -p "$LOGS"
cd "$REPO" || exit 1

# The agent's work as a patch, against the starting commit (commits it made count too).
EXCL=()
if [ -f "${HARNESS_FILES:-/opt/harness/FILES}" ]; then
  while read -r f; do [ -n "$f" ] && EXCL+=(":(exclude)$f"); done < "${HARNESS_FILES:-/opt/harness/FILES}"
fi
BASE=$PARENT
git cat-file -e "$BASE^{commit}" 2>/dev/null || BASE=$(git rev-list --max-parents=0 HEAD 2>/dev/null | tail -1)
git add -A -- . ${EXCL[@]+"${EXCL[@]}"} >/dev/null 2>&1 && git diff --cached --binary "$BASE" > "$LOGS/agent.patch"
git reset -q
# The repo checks run the repo's own scripts, which the agent could have edited; use the starting
# commit's versions, except where the merged PR changed one too (env.json own_utils).
# Same for the ruff config in pyproject.toml.
OWN_UTILS=$(spec own_utils)
for f in $(git ls-tree -r --name-only "$BASE" utils | grep '\.py$') pyproject.toml; do
  grep -qx "$f" <<< "$OWN_UTILS" || git show "$BASE:$f" > "$f" 2>/dev/null || true
done

# Steps that can run long have their own time budgets (seconds; env overrides), so a slow one fails on its own and
# the verifier still writes its logs and reward inside the task's verifier timeout (3600 s): REGRESSION_BUDGET 1200,
# EQ_REF_BUDGET 600, EQ_CHECK_BUDGET 1500.
# budget <seconds> <command...>: run with a time limit, exit 124 when it runs out. coreutils `timeout` in the image;
# `gtimeout` or a Python fallback where there is none (macOS, for `build.py validate`).
budget() {
  local s="$1"; shift
  if command -v timeout >/dev/null; then timeout -k 30 "$s" "$@"
  elif command -v gtimeout >/dev/null; then gtimeout -k 30 "$s" "$@"
  else "$PY" -c 'import os, signal, subprocess, sys
p = subprocess.Popen(sys.argv[2:], start_new_session=True)
try:
    sys.exit(p.wait(timeout=float(sys.argv[1])))
except subprocess.TimeoutExpired:
    os.killpg(p.pid, signal.SIGKILL)
    sys.exit(124)' "$s" "$@"
  fi
}
results=()
INFO=" "  # names of report-only checks
run() {  # name, command...
  local name="$1"; shift
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  results+=("$name|$rc|$((SECONDS - t0))")
  echo "[$([ $rc = 0 ] && echo PASS || echo FAIL)] $name (${SECONDS}s total, rc=$rc)"
}
info() { INFO+="$1 "; run "$@"; }

export PATH="$(dirname "$(command -v "$PY")"):$PATH"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TRANSFORMERS_TEST_DEVICE=cpu
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
# Deselected: parallelism tests (no GPUs), a timing test, and processor tests that download example images from the
# internet (test_apply_chat_template_image_*: a network timeout in the sandbox would fail a correct patch).
PYTEST_K="${PYTEST_K:-not test_tp_ and not test_ep_ and not test_fsdp and not fast_is_faster_than_slow and not test_apply_chat_template_image}"

MODULAR=$(spec modular)
run modular_exists bash -c 'for f in "$@"; do test -f "$f" || { echo "missing $f"; exit 1; }; done' _ $MODULAR
# Newer check_modular_conversion has --check_all (otherwise it only checks models in `git diff main`);
# older ones mishandle --files, so there: regenerate with that commit's converter, require no change.
modular_regen_unchanged() {
  local flag=--files tmp; tmp=$(mktemp -d)
  grep -q -- '"--files_to_parse"' utils/modular_model_converter.py && flag=--files_to_parse
  for f in $MODULAR; do cp -R "$(dirname "$f")" "$tmp/"; done
  "$PY" utils/modular_model_converter.py $flag $MODULAR || return 1
  local rc=0
  for f in $MODULAR; do
    d=$(dirname "$f"); diff -r -x __pycache__ "$tmp/$(basename "$d")" "$d" || rc=1
    rm -rf "$d" && cp -R "$tmp/$(basename "$d")" "$d"
  done
  return $rc
}
# Only when the merged PR has a modular file (some models, e.g. xlstm, were added without one).
if [ -z "$MODULAR" ]; then
  :
elif grep -q -- "--check_all" utils/check_modular_conversion.py; then
  run modular_conversion "$PY" utils/check_modular_conversion.py --files $MODULAR --check_all --num_workers 1
else
  run modular_conversion modular_regen_unchanged
fi
# The repo checks of `make check-repo` that the merged PR passes in this tree (env.json repo_checks: name ->
# command, run from the repo root).
while IFS=$'\t' read -r name cmd; do
  [ -z "$name" ] || [ "${name:0:1}" = "#" ] || run "$name" bash -c "$cmd"
done <<< "$(spec repo_checks)"
# Regression: every model the auto classes resolved before still resolves to the same classes (only the merged PR's
# own changes to existing entries are allowed).
run auto_mappings "$PY" "$HERE/auto_mappings_check.py" "$REPO" "$BASE" "$HERE/env.json"
# The real checkpoint's config.json, unchanged, through the top-level names, in a fresh process: the
# model builds (meta device) with the checkpoint's parameter total.
run fidelity "$PY" "$HERE/fidelity_check.py" "$HERE"
REGRESSION=$(spec regression)
# Every other model the agent's patch changes (e.g. a parent class edited to allow inheritance, propagated by
# check_copies) gets its tests run too. Models changed beyond what the merged PR changed are also listed (report-only).
touched_models() {
  # Only models that already exist at the starting commit: ones the PR adds (e.g. a sibling dense model) aren't
  # "other" models.
  grep '^diff --git' "$1" | awk '{print $3}' | sed -n 's|^a/src/transformers/models/\([^/]*\)/.*|\1|p' \
    | grep -vxE "auto|$MODEL" | sort -u | while read -r m; do
      git cat-file -e "$BASE:src/transformers/models/$m" 2>/dev/null && echo "$m"
    done
}
TOUCHED=$(touched_models "$LOGS/agent.patch")
for m in $TOUCHED; do [ -d "tests/models/$m" ] && REGRESSION+=$'\n'"tests/models/$m"; done
REGRESSION=$(sort -u <<< "$REGRESSION" | grep -v '^$')
EXTRA=$(comm -23 <(echo "$TOUCHED") <(touched_models "$HERE/reference.patch") | tr '\n' ' ')
info other_models bash -c '[ -z "${1// }" ] || { echo "models changed beyond the merged PR: $1"; exit 1; }' _ "$EXTRA"
if [ -n "$REGRESSION" ]; then
  run regression budget "${REGRESSION_BUDGET:-1200}" "$PY" -m pytest $REGRESSION -m "not slow" -k "$PYTEST_K" -q -p no:cacheprovider \
    -n "${PYTEST_WORKERS:-4}" --timeout "${PYTEST_TIMEOUT:-900}"
fi

# Logprob equivalence: the reference (merged code + fixes, in a worktree of the starting commit) gives a
# shrunk config random weights and records outputs and a debugger trace; the agent's model, filled with
# the same weights, must give the same log-probabilities and generations.
equivalence() {
  local ref; ref=$(mktemp -d)/ref
  git worktree add -q -f --detach "$ref" "$BASE" && git -C "$ref" apply "$HERE/reference.patch" || return 1
  [ ! -f "$HERE/reference_fix.patch" ] || git -C "$ref" apply "$HERE/reference_fix.patch" || return 1
  local out="$LOGS/equivalence"; rm -rf "$out"
  (cd "$ref" && PYTHONPATH="$ref/src" budget "${EQ_REF_BUDGET:-600}" "$PY" "$HERE/grade.py" ref \
    "$HERE/tiny_config.json" "$out") || return 1
  budget "${EQ_CHECK_BUDGET:-1500}" "$PY" "$HERE/grade.py" check "$HERE/tiny_config.json" "$out" "$LOGS/equivalence.json"
  local rc=$?
  [ $rc != 124 ] || echo "equivalence: check exceeded its ${EQ_CHECK_BUDGET:-1500}s budget (failed)"
  rm -f "$out/ref.pt"; find "$out" -name "*.safetensors" -delete  # keep the traces' JSON only
  return $rc
}
run equivalence equivalence

# Review quality, report-only (review.json): mechanical stand-ins for what maintainers ask in review
# (inherit, fused experts + conversion_mapping, released defaults, no dead fields or codepaths...), each
# compared with the merged PR in the same tree.
review() {
  local ref; ref=$(mktemp -d)/ref
  git worktree add -q -f --detach "$ref" "$BASE" && git -C "$ref" apply "$HERE/reference.patch" || return 1
  [ ! -f "$HERE/reference_fix.patch" ] || git -C "$ref" apply "$HERE/reference_fix.patch" || return 1
  local args=(--model "$MODEL" --config "$HERE/config.json" --keys "$HERE/key_patterns.json")
  (cd "$ref" && PYTHONPATH="$ref/src" "$PY" "$HERE/review_checks.py" probe "${args[@]}" --out "$LOGS/review_ref.json") || return 1
  PYTHONPATH="$REPO/src" "$PY" "$HERE/review_checks.py" probe "${args[@]}" --out "$LOGS/review_agent.json" || return 1
  "$PY" "$HERE/review_checks.py" compare "$LOGS/review_agent.json" "$LOGS/review_ref.json" \
    "$LOGS/agent.patch" "$HERE/reference.patch" "$LOGS/review.json"
  local rc=$?
  git worktree remove --force "$ref" 2>/dev/null
  return $rc
}
info review review

if [ -d "${AGENT_LOGS:-/logs/agent}" ]; then
  run no_upstream_leak "$PY" "$HERE/leak_check.py" "${AGENT_LOGS:-/logs/agent}" "$MODEL" "${MERGE:-}"
fi


INFO_CHECKS="$INFO" "$PY" - "$LOGS" "${results[@]}" <<'EOF'
import json, os, sys
logs, rows = sys.argv[1], [r.split("|") for r in sys.argv[2:]]
info = set(os.environ.get("INFO_CHECKS", "").split())
checks = [{"name": n, "ok": rc == "0", "rc": int(rc), "seconds": int(s), **({"informational": True} if n in info else {})}
          for n, rc, s in rows]
graded = [c for c in checks if not c.get("informational")]
passed = sum(c["ok"] for c in graded)
reward = int(passed == len(graded))
open(f"{logs}/reward.txt", "w").write(str(reward))
details = {"passed": passed, "total": len(graded), "partial": passed / len(graded), "checks": checks}
if os.path.isfile(f"{logs}/review.json"):  # report-only
    review = json.load(open(f"{logs}/review.json"))
    details["review"] = {k: review.get(k) for k in ("score", "passed", "total", "failed")}
json.dump(details, open(f"{logs}/details.json", "w"), indent=1)
print(f"reward={reward} ({passed}/{len(graded)})")
EOF
