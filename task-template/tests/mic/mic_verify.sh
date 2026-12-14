#!/bin/bash
# MIC equivalence, run by a task's verify.sh in place of grade.py (shipped as tests/mic/mic_verify.sh):
#   REPO=<agent's transformers repo> LOGS=<logs dir> PY=<python> bash tests/mic/mic_verify.sh
# For each fixture tests/mic/fx/<kind>/ (the vendor's checkpoint format, shrunk: native/; the reference's outputs on
# those weights: ref.pt; the reference's private config: config.json), the agent's model must reproduce ref.pt through
# one of its own conversion routes, with its own config (the private config is never given to the agent's code):
#   A  src/transformers/models/<model>/convert_*.py --input_dir native/ --output_dir <tmp>, then from_pretrained(<tmp>)
#      (the config.json the converter wrote; its generation_config.json dropped)
#   B  from_pretrained(native/) through the agent's conversion mapping, when the release is in Hub format (a
#      config.json with a model_type)
# PASS when every fixture passes by some route. Writes $LOGS/equivalence.json (+ per-route reports in $LOGS/mic/).
set -u
MICD="$(cd "$(dirname "$0")" && pwd)"
HERE="$(dirname "$MICD")"
REPO="${REPO:-/app/transformers}"; LOGS="${LOGS:-/logs/verifier}"; PY="${PY:-python}"
export MIC_TESTS="$HERE"
m=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$HERE/env.json")
OUT="$LOGS/mic"; rm -rf "$OUT"; mkdir -p "$OUT"
SRC="$REPO/src"
ALL=0
for fx in "$MICD"/fx/*/; do
  fx="${fx%/}"; k=$(basename "$fx"); pass=1
  for conv in "$SRC"/transformers/models/"$m"/convert_*.py; do
    [ -f "$conv" ] || continue
    name=$(basename "$conv" .py); T=$(mktemp -d)
    if (cd /tmp && PYTHONPATH="$SRC" "$PY" "$conv" --input_dir "$fx/native" --output_dir "$T" > "$OUT/$k-A-$name.convert.log" 2>&1) \
        && [ -n "$(find "$T" -maxdepth 1 \( -name '*.safetensors' -o -name '*.bin' \))" ]; then
      rm -f "$T/generation_config.json"
      (cd /tmp && PYTHONPATH="$SRC" "$PY" "$MICD/check.py" "$T" "$OUT/$k-A-$name.pt" --ref "$fx/ref.pt" \
        --graded-config "$fx/config.json" > "$OUT/$k-A-$name.log" 2>&1)
      (cd /tmp && PYTHONPATH="$SRC" "$PY" "$MICD/compare.py" "$m" "$fx/ref.pt" "$OUT/$k-A-$name.pt" "$OUT/$k-A-$name.json" \
        > "$OUT/$k-A-$name.verdict" 2>&1) && pass=0
    else
      "$PY" -c 'import json,sys; l=[x for x in open(sys.argv[1], errors="replace").read().splitlines() if x.strip()]
json.dump({"ok": False, "error": "converter failed: " + (l[-1] if l else "")[:300]}, open(sys.argv[2], "w"))' \
        "$OUT/$k-A-$name.convert.log" "$OUT/$k-A-$name.json"
    fi
    rm -rf "$T"
    [ $pass = 0 ] && break
  done
  if [ $pass != 0 ] && "$PY" -c 'import json,sys; sys.exit("model_type" not in json.load(open(sys.argv[1])))' \
      "$fx/native/config.json" 2>/dev/null; then
    (cd /tmp && PYTHONPATH="$SRC" "$PY" "$MICD/check.py" "$fx/native" "$OUT/$k-B.pt" --ref "$fx/ref.pt" \
      --graded-config "$fx/config.json" --diagnose "$fx/ref.pt" > "$OUT/$k-B.log" 2>&1)
    (cd /tmp && PYTHONPATH="$SRC" "$PY" "$MICD/compare.py" "$m" "$fx/ref.pt" "$OUT/$k-B.pt" "$OUT/$k-B.json" \
      > "$OUT/$k-B.verdict" 2>&1) && pass=0
  fi
  echo "[$([ $pass = 0 ] && echo PASS || echo FAIL)] fixture $k"
  [ $pass = 0 ] || ALL=1
  rm -f "$OUT"/$k-*.pt
done
"$PY" - "$OUT" "$LOGS/equivalence.json" "$ALL" <<'EOF'
import glob, json, os, sys
out, dst, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
routes = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, "*.json")))}
json.dump({"ok": rc == 0, "grader": "mic", "routes": routes}, open(dst, "w"), indent=1, default=str)
for k, v in routes.items():
    print(k, "ok" if v.get("ok") else "FAIL", "max_abs", v.get("max_abs"), "load", sorted((v.get("load_problems") or {})),
          (v.get("error") or "")[-200:])
EOF
exit $ALL
