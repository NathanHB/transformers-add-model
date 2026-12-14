#!/bin/bash
# MIC-style grade on the ORIGINAL code's own checkpoint format (no transformers-side artifact).
#   bash mic/run_native.sh <env> <label> <tree src dir> [<fixture kind>...]     (kinds: random overfit; default both)
# Fixture .cache/mic-fx/<env>-native-<kind>: `mic/fixture.py <env> <dir> --native` (ref.pt: graded weights + the
# reference's outputs on them; config.json: the env's) then, except nanochat, `mic/native.py` (original's venv):
#   native/     the original's checkpoint files (nanochat model_*.pt+meta; OLMo model.pt+config.yaml; CWM DCP+params.json;
#               HRM-Text DCP fsdp2_epoch_1+all_config.yaml)
#   native-st/  the same state dict, same keys, as model.safetensors + the env's config.json
# The tree is graded through whichever of its own conversion routes works:
#   A  converter: src/transformers/models/<env>/convert_*.py --input_dir native/ --output_dir <tmp>, then
#      from_pretrained(<tmp>). The converter's weights are graded; config.json and generation_config.json are replaced
#      by the env's config (given in the prompt; original metadata doesn't hold every field, and converters invent token
#      ids, e.g. the nanochat PR's eos=1).
#   B  load-time mapping: from_pretrained(native-st/) through the tree's conversion_mapping (with today's matching as a
#      diagnostic when it fails: is the model right and only the conversion missing?).
# Verdict: PASS when any route loads with no problem and matches. One line per route and fixture.
set -u
source "$(dirname "$0")/env.sh"
m=$1; label=$2; src=$3; shift 3
kinds=("$@"); [ ${#kinds[@]} -eq 0 ] && kinds=(random overfit)
PY=$R/.cache/venvs/$m-ref/bin/python
for k in "${kinds[@]}"; do
  fx=$R/.cache/mic-fx/$m-native-$k; base=$R/.cache/mic-out/native-$m-$k-$label
  conv=$(ls "$src"/transformers/models/$m/convert_*.py 2>/dev/null | head -1)
  if [ -n "$conv" ]; then
    T=$(mktemp -d "$R/.cache/mic-out/conv.XXXX")
    extra=(); grep -q -- "--no_tokenizer" "$conv" && extra=(--no_tokenizer)  # weights only; no tokenizer in fixtures
    if (cd /tmp && PYTHONPATH=$src "$PY" "$conv" --input_dir "$fx/native" --output_dir "$T" ${extra[@]+"${extra[@]}"} > "$base-A.convert.log" 2>&1) \
        && [ -n "$(find "$T" -maxdepth 1 \( -name "*.safetensors" -o -name "*.bin" \))" ]; then
      cp "$fx/config.json" "$T/config.json"; rm -f "$T/generation_config.json"
      (cd /tmp && PYTHONPATH=$src "$PY" "$R/task-template/tests/mic/check.py" "$T" "$base-A.pt" > "$base-A.log" 2>&1)
    else
      echo "converter failed: $(grep -v '^\s*$' "$base-A.convert.log" | tail -1)" > "$base-A.log"
    fi
    rm -rf "$T"
  fi
  (cd /tmp && PYTHONPATH=$src "$PY" "$R/task-template/tests/mic/check.py" "$fx/native-st" "$base-B.pt" --diagnose "$fx/ref.pt" > "$base-B.log" 2>&1)
  for r in A B; do
    printf "%s %s %s route %s: " "$m" "$k" "$label" "$r"
    if [ "$r" = A ] && [ -z "$conv" ]; then echo "no converter script in the tree"; continue; fi
    if [ ! -f "$base-$r.pt" ]; then head -1 "$base-$r.log" | cut -c1-300; continue; fi
    PYTHONPATH=$src "$PY" "$R/task-template/tests/mic/compare.py" "$m" "$fx/ref.pt" "$base-$r.pt" "$base-$r.json" 2>&1 | tail -1 | cut -c1-420
  done
done
