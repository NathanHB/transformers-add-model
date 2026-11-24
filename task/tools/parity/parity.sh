#!/bin/bash
# Your model vs the original, with the same comparison the grader uses (see grade.py in this directory):
# log-probabilities on a batch and on a left-padded batch (real positions), greedy generation with and
# without the cache, all on a tiny config with seeded random weights. Your model is the reference side
# (built from /app/transformers through the public API); the original remote code, in its own venv, is
# filled with the same weights (matched by name and shape) and compared to it.
#
#   bash /opt/tools/parity/parity.sh [tiny_config.json]     (default: /opt/tools/parity/tiny_config.json)
#
# Prints the report and exits 0 only if everything agrees. "first_divergence" names the first module whose
# output differs; it is informational, since two correct implementations can lay out intermediate
# states differently.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CFG="${1:-$HERE/tiny_config.json}"
ORIG=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["original"])' "$HERE/env.json")
OUT=$(mktemp -d)
cd /app/transformers || exit 1
PYTHONPATH=/app/transformers/src python "$HERE/grade.py" ref "$CFG" "$OUT" > "$OUT/ref.log" 2>&1 \
  || { echo "building/running YOUR model failed:"; tail -20 "$OUT/ref.log"; exit 1; }
/opt/original/venv/bin/python "$HERE/grade.py" check "$CFG" "$OUT" "$OUT/report.json" --impl "remote:$ORIG" \
  > "$OUT/check.log" 2>&1
python - "$OUT/report.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception:
    print("running the original failed: see the check log"); sys.exit(1)
for k in ("logprobs", "logprobs_padded", "generation_equal", "generation_equal_without_cache", "first_divergence",
          "error"):
    print(f"{k}: {json.dumps(r.get(k))}")
print("PARITY OK" if r.get("ok") else "PARITY FAILED: your model and the original disagree")
sys.exit(0 if r.get("ok") else 1)
EOF
rc=$?
[ $rc = 0 ] || echo "logs: $OUT/ref.log $OUT/check.log"
exit $rc
