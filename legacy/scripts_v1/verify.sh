#!/bin/bash
# Reward for an "add <model> to transformers" env. Copied into envs/<m>/tests/.
#   REPO=/app/transformers MODEL=jais2 [LOGS=/logs/verifier] [PYTHON=python] bash verify.sh
# Copies the PR's own tests (tests/hidden/, mirroring repo paths) into the repo and runs
# targets.txt on CPU without slow tests, then the repo consistency checks for modular.txt,
# checkpoint fidelity, regression.txt (existing tests of other models the PR touched) and
# a leak check. reward=1 only if all pass; details.json has per-check results.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="${REPO:-/app/transformers}"
LOGS="${LOGS:-/logs/verifier}"
PY="${PYTHON:-python}"
: "${MODEL:?set MODEL}"
mkdir -p "$LOGS"
cd "$REPO" || exit 1

# The agent's work as a patch (harness2's deliverable), taken before the hidden tests go in.
# Harness files an agent wrapper copied into the repo are listed in $HARNESS_FILES; leave them out.
EXCL=()
if [ -f "${HARNESS_FILES:-/opt/harness/FILES}" ]; then
  while read -r f; do [ -n "$f" ] && EXCL+=(":(exclude)$f"); done < "${HARNESS_FILES:-/opt/harness/FILES}"
fi
# Paper variant (tests/VISIBLE_TESTS): the tests were given to the agent, so they aren't its work.
if [ -f "$HERE/VISIBLE_TESTS" ]; then
  while read -r f; do EXCL+=(":(exclude)$f"); done < <(cd "$HERE/hidden" && find . -type f | sed 's#^\./##')
fi
# Files the env gave the agent at the repo root (paper/, reference_code/ in the no-tests variant) aren't its work.
EXCL+=(":(exclude)paper" ":(exclude)reference_code")
[ -d paper ] && ls paper > "$LOGS/paper_files.txt"
# Diff against the env's starting commit (the image has no history before it), so commits the
# agent made are part of its work too.
BASE=${PARENT:-}
git cat-file -e "$BASE^{commit}" 2>/dev/null || BASE=$(git rev-list --max-parents=0 HEAD 2>/dev/null | tail -1)
BASE=${BASE:-HEAD}
git add -A -- . ${EXCL[@]+"${EXCL[@]}"} >/dev/null 2>&1 && git diff --cached --binary "$BASE" > "$LOGS/agent.patch"
git reset -q
# The repo checks run the repo's own scripts, which the agent could have edited; use the starting
# commit's versions, except where the merged PR changed one too (own_utils.txt).
for f in utils/check_modular_conversion.py utils/check_copies.py utils/check_dummies.py utils/check_inits.py \
         utils/modular_model_converter.py; do
  grep -qx "$f" "$HERE/own_utils.txt" 2>/dev/null || git show "$BASE:$f" > "$f" 2>/dev/null || true
done
# Paper variant: were the given tests in the repo? (oracle/null scores don't depend on it, so a
# broken upload would go unnoticed.) Informational, not part of the reward.
if [ -f "$HERE/VISIBLE_TESTS" ]; then
  n=0; t=0
  while read -r f; do t=$((t + 1)); [ -f "$f" ] && n=$((n + 1)); done < <(cd "$HERE/hidden" && find . -type f | sed 's#^\./##')
  echo "$n/$t" > "$LOGS/visible_tests.txt"
fi

# No-tests variant (tests/AGENT_TESTS): keep the tests the agent wrote, to run them on its own
# code and on the merged one after grading.
if [ -f "$HERE/AGENT_TESTS" ]; then
  rm -rf "$LOGS/agent_tests" && mkdir -p "$LOGS/agent_tests"
  while read -r d; do
    [ -n "$d" ] && [ -d "$d" ] && mkdir -p "$LOGS/agent_tests/$(dirname "$d")" && cp -R "$d" "$LOGS/agent_tests/$d"
  done < "$HERE/new_test_dirs.txt"
fi

# The agent's own tests for the new model(s) are replaced by the contributor's; shared test
# files the PR changed are overwritten with the PR's versions.
while read -r d; do [ -n "$d" ] && rm -rf "$d"; done < "$HERE/new_test_dirs.txt"
cp -R "$HERE/hidden/." .
TARGETS=$(cat "$HERE/targets.txt")
MODULAR=$(cat "$HERE/modular.txt")
REGRESSION=$(cat "$HERE/regression.txt" 2>/dev/null)
# Tests excluded from the reward: a file is --ignore'd, a node id is --deselect'ed.
SKIP=()
while read -r t; do
  [ -z "$t" ] && continue
  case "$t" in *.py) SKIP+=(--ignore "$t");; *) SKIP+=(--deselect "$t");; esac
done < <(cat "$HERE/deselect.txt" 2>/dev/null)

results=()
# Checks the merged PR itself fails can't be part of this env's reward (tests/skip_checks.txt).
SKIPCHECKS=" $(grep -v '^#' "$HERE/skip_checks.txt" 2>/dev/null | tr '\n' ' ') "
run() {  # name, command...
  local name="$1"; shift
  case "$SKIPCHECKS" in *" $name "*) echo "[SKIP] $name (fails on the merged PR itself)"; return 0;; esac
  local t0=$SECONDS
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  results+=("$name|$rc|$((SECONDS - t0))")
  echo "[$([ $rc = 0 ] && echo PASS || echo FAIL)] $name (${SECONDS}s total, rc=$rc)"
}

# check_copies / the modular converter shell out to ruff; use the one next to $PY.
export PATH="$(dirname "$(command -v "$PY")"):$PATH"
# Grading runs after the agent is done, so Hub access here can't leak anything to it; processor
# and some regression tests download small tokenizer/processor files from the Hub.
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TRANSFORMERS_TEST_DEVICE=cpu
# One math thread per pytest worker. Containers often expose the host's core count, so torch's
# default (a thread per visible core) oversubscribes the CPUs and slows tiny-model tests ~100x.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" TOKENIZERS_PARALLELISM=false
# test_tp_*/test_ep_* spawn multi-process tensor/expert-parallel runs of shared plumbing;
# they're host-dependent (refuse to run on macOS MPS) and say little about the model.
# *fast_is_faster_than_slow* are timing benchmarks: they measure the machine, not the agent.
run pytest "$PY" -m pytest $TARGETS ${SKIP[@]+"${SKIP[@]}"} -m "not slow" -k "${PYTEST_K:-not test_tp_ and not test_ep_ and not test_fsdp and not fast_is_faster_than_slow}" -q -p no:cacheprovider \
  -n "${PYTEST_WORKERS:-4}" --timeout "${PYTEST_TIMEOUT:-900}" --junitxml "$LOGS/junit.xml"
run modular_exists bash -c 'for f in "$@"; do test -f "$f" || { echo "missing $f"; exit 1; }; done' _ $MODULAR
# --check_all: otherwise newer versions only check models in `git diff main`, which is empty in
# the env. Older versions don't have these flags and check exactly the files given.
# Old versions also mishandle --files, so there: regenerate with that commit's own converter
# and require the generated files to be unchanged.
modular_regen_unchanged() {
  local flag=--files tmp; tmp=$(mktemp -d)
  grep -q -- '"--files_to_parse"' utils/modular_model_converter.py && flag=--files_to_parse
  for f in $MODULAR; do cp -R "$(dirname "$f")" "$tmp/"; done
  "$PY" utils/modular_model_converter.py $flag $MODULAR || return 1
  local rc=0
  for f in $MODULAR; do
    d=$(dirname "$f"); diff -r "$tmp/$(basename "$d")" "$d" || rc=1
    rm -rf "$d" && cp -R "$tmp/$(basename "$d")" "$d"
  done
  return $rc
}
if grep -q -- "--check_all" utils/check_modular_conversion.py; then
  run modular_conversion "$PY" utils/check_modular_conversion.py --files $MODULAR --check_all --num_workers 1
else
  run modular_conversion modular_regen_unchanged
fi
run copies "$PY" utils/check_copies.py
run dummies "$PY" utils/check_dummies.py
run inits "$PY" utils/check_inits.py
# The hidden tests use tiny random configs; this builds the model from the real checkpoint's
# config (meta device) and requires the checkpoint's parameter total.
if [ -d "$HERE/checkpoint" ]; then
  run fidelity "$PY" "$HERE/checkpoint/fidelity_check.py" "$HERE/checkpoint"
fi
# Changes to shared code must not break models that already exist.
if [ -n "$REGRESSION" ]; then
  run regression "$PY" -m pytest $REGRESSION ${SKIP[@]+"${SKIP[@]}"} -m "not slow" -k "${PYTEST_K:-not test_tp_ and not test_ep_ and not test_fsdp and not fast_is_faster_than_slow}" -q \
    -p no:cacheprovider -n "${PYTEST_WORKERS:-4}" --timeout "${PYTEST_TIMEOUT:-900}"
fi

# No-tests variant with tests/equivalence/: the model, built from a shrunk checkpoint config.json with
# random weights, must compute what the reference does (scripts/equivalence.py). The reference is the
# merged code plus later fixes to the model, in a worktree of the starting commit.
equivalence() {
  local ref; ref=$(mktemp -d)/ref
  git worktree add -q -f --detach "$ref" "$BASE" && git -C "$ref" apply "$HERE/reference.patch" || return 1
  [ ! -f "$HERE/equivalence/reference_fix.patch" ] || git -C "$ref" apply "$HERE/equivalence/reference_fix.patch" || return 1
  (cd "$ref" && PYTHONPATH="$ref/src" "$PY" "$HERE/equivalence/equivalence.py" ref "$HERE/equivalence/tiny_config.json" "$LOGS/equivalence_ref.pt") || return 1
  "$PY" "$HERE/equivalence/equivalence.py" check "$HERE/equivalence/tiny_config.json" "$LOGS/equivalence_ref.pt" "$LOGS/equivalence.json"
  local rc=$?; rm -f "$LOGS/equivalence_ref.pt"; return $rc
}
if [ -d "$HERE/equivalence" ]; then
  run equivalence equivalence
fi

# Under Harbor the agent's logs are in /logs/agent. The merged implementation is public, so an
# agent action that fetches it from GitHub/PyPI/docs (or names the merge commit) scores 0.
if [ -d "${AGENT_LOGS:-/logs/agent}" ]; then
  run no_upstream_leak "$PY" "$HERE/leak_check.py" "${AGENT_LOGS:-/logs/agent}" "$MODEL" "${MERGE:-}"
fi

# tests/info_checks.txt: checks that run and are reported but don't count (e.g. the contributor's tests
# where output equivalence grades the model instead).
INFO_CHECKS="$(grep -v '^#' "$HERE/info_checks.txt" 2>/dev/null | tr '\n' ' ')" "$PY" - "$LOGS" "${results[@]}" <<'EOF'
import json, os, sys, xml.etree.ElementTree as ET
logs, rows = sys.argv[1], [r.split("|") for r in sys.argv[2:]]
info = set(os.environ.get("INFO_CHECKS", "").split())
checks = [{"name": n, "ok": rc == "0", "rc": int(rc), "seconds": int(s), **({"informational": True} if n in info else {})}
          for n, rc, s in rows]
tests = {}
try:
    s = ET.parse(f"{logs}/junit.xml").getroot()
    s = s if s.tag == "testsuite" else s[0]
    tests = {k: int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    tests["passed"] = tests["tests"] - tests["failures"] - tests["errors"] - tests["skipped"]
except Exception as e:
    tests = {"error": str(e)}
# pytest exits 0 on "all skipped"; require at least one real pass.
if tests.get("passed", 0) == 0:
    checks[0]["ok"] = False
graded = [c for c in checks if not c.get("informational")]
passed = sum(c["ok"] for c in graded)
reward = int(passed == len(graded))
open(f"{logs}/reward.txt", "w").write(str(reward))
json.dump({"passed": passed, "total": len(graded), "partial": passed / len(graded),
           "tests": tests, "checks": checks}, open(f"{logs}/details.json", "w"), indent=1)
print(f"tests={tests}\nreward={reward} ({passed}/{len(graded)})")
EOF

# No-tests variant, informational (not in the reward): the agent's tests on its own code and on
# the merged implementation (tests/reference.patch on the starting commit). A test that passes on
# the agent's code but fails on the merged one either catches a gap in the merged code or encodes
# a wrong reading of the paper; agent_tests.json lists them for review.
if [ -f "$HERE/AGENT_TESTS" ]; then
  DIRS=$(cat "$HERE/new_test_dirs.txt")
  agent_pytest() {  # junit path; runs in the cwd
    for d in $DIRS; do rm -rf "$d"; done
    cp -R "$LOGS/agent_tests/." .
    local present=(); for d in $DIRS; do [ -d "$d" ] && present+=("$d"); done
    [ ${#present[@]} = 0 ] && return 0
    timeout "${AGENT_TESTS_BUDGET:-1200}" "$PY" -m pytest "${present[@]}" -m "not slow" \
      -k "${PYTEST_K:-not test_tp_ and not test_ep_ and not test_fsdp and not fast_is_faster_than_slow}" -q \
      -p no:cacheprovider -n "${PYTEST_WORKERS:-4}" --timeout 300 --junitxml "$1" > "${1%.xml}.log" 2>&1
  }
  agent_pytest "$LOGS/agent_tests_own.xml"
  REF=$(mktemp -d)/ref
  if git worktree add -q -f --detach "$REF" "$BASE" 2>"$LOGS/agent_tests_ref_setup.log" \
     && git -C "$REF" apply "$HERE/reference.patch" 2>>"$LOGS/agent_tests_ref_setup.log" \
     && { [ ! -f "$HERE/equivalence/reference_fix.patch" ] \
          || git -C "$REF" apply "$HERE/equivalence/reference_fix.patch" 2>>"$LOGS/agent_tests_ref_setup.log"; }; then
    (cd "$REF" && PYTHONPATH="$REF/src" agent_pytest "$LOGS/agent_tests_ref.xml")
  fi
  "$PY" - "$LOGS" <<'EOF'
import glob, json, os, sys, xml.etree.ElementTree as ET
logs = sys.argv[1]
def outcomes(path):  # node id -> passed/failed/skipped, or None if the run didn't finish
    if not os.path.isfile(path):
        return None
    out = {}
    for c in ET.parse(path).getroot().iter("testcase"):
        tid = f"{c.get('classname')}::{c.get('name')}"
        out[tid] = "failed" if c.find("failure") is not None or c.find("error") is not None \
            else "skipped" if c.find("skipped") is not None else "passed"
    return out
files = [f for f in glob.glob(f"{logs}/agent_tests/**/test_*.py", recursive=True)]
own, ref = outcomes(f"{logs}/agent_tests_own.xml"), outcomes(f"{logs}/agent_tests_ref.xml")
count = lambda o: None if o is None else {k: sum(v == k for v in o.values()) for k in ("passed", "failed", "skipped")}
d = {"test_files": len(files), "own": count(own), "reference": count(ref)}
if own is not None and ref is not None:
    d["pass_own_fail_reference"] = sorted(t for t, v in own.items() if v == "passed" and ref.get(t) == "failed")
    d["fail_own_pass_reference"] = sorted(t for t, v in own.items() if v == "failed" and ref.get(t) == "passed")
path = f"{logs}/details.json"
det = json.load(open(path))
det["agent_tests"] = d
json.dump(det, open(path, "w"), indent=1)
print(f"agent_tests={json.dumps(d)[:400]}")
EOF
fi
