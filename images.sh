#!/bin/bash
# Build the sandbox image of each task from tasks/<model>/environment/ (run `python3 build.py <model>` first) and push
# it to the registry the runs use (launch.sh, fixture-builder/build.sh):
#
#   ./images.sh <model> [model ...]         -> cr.hf.co/saylortwift/transformers-add-model-sandbox:<model>[-gpu]
#   TAG_SUFFIX=-check ./images.sh glm       -> ...:glm-check (try it without replacing the tag the runs use)
#
# HF builds the image: environment/ is mirrored into a private Docker Space, SaylorTwift/<model>-sandbox[-gpu]
# ("-gpu" when the spec has a "gpu" section, as for the task), plus a one-line CMD so the Space itself stays up.
# Once it is built, `hf containers copy --job` copies the Space's image to the registry.
# Needs `hf` logged in, and `docker login registry.hf.space` (copy reads the private Space image with it).
set -eu
cd "$(dirname "$0")"
OWNER=${OWNER:-SaylorTwift}
REGISTRY=cr.hf.co/saylortwift/transformers-add-model-sandbox
REV=$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- build.py task-template models || echo -dirty)

stage() { hf spaces info "$1" --json 2>/dev/null | python3 -c "import json,sys; print((json.load(sys.stdin).get('runtime') or {}).get('stage'))"; }

one() {
  local m=$1 g tag sp stg dir t
  [ -f "tasks/$m/environment/Dockerfile" ] || { echo "$m: no tasks/$m (run python3 build.py $m)"; return 1; }
  g=$(python3 -c "import json,sys; print('-gpu' if json.load(open(sys.argv[1])).get('gpu') else '')" "models/$m.json")
  tag=${m//_/-}$g; sp=$OWNER/${m//_/-}-sandbox$g
  stg=$(mktemp -d); dir=$stg/ctx
  cp -R "tasks/$m/environment" "$dir"
  grep -q '^CMD \["python", "-m", "http.server", "7860"\]' "$dir/Dockerfile" \
    || printf '\nCMD ["python", "-m", "http.server", "7860"]\n' >> "$dir/Dockerfile"
  # the card names the project commit the image comes from (and makes every run a new commit, hence a rebuild)
  printf -- '---\ntitle: %s task image\nsdk: docker\napp_port: 7860\npinned: false\n---\nImage of the `%s` task of transformers-add-model, built from tasks/%s/environment at project commit %s.\n' \
    "$m" "$m" "$m" "$REV" > "$dir/README.md"
  hf repos create "$sp" --type space --space-sdk docker --private --exist-ok > /dev/null || { echo "$m: cannot create $sp"; return 1; }
  # mirror: files the Space has and environment/ doesn't are deleted
  hf upload "$sp" "$dir" . --repo-type space --delete "*" --commit-message "$m image from project $REV" > /dev/null \
    || { echo "$m: upload to $sp failed"; return 1; }
  rm -rf "$stg"
  for _ in $(seq 60); do t=$(stage "$sp"); [ "$t" = BUILDING ] && break; sleep 10; done   # the new build starts
  hf spaces wait "$sp" --timeout 3h > /dev/null 2>&1 || true
  t=$(stage "$sp")
  case $t in RUNNING|RUNTIME_ERROR|SLEEPING|PAUSED|APP_STARTING) ;; *) echo "$m: Space build ended $t (hf spaces logs $sp --build)"; return 1 ;; esac
  # (set -e is off inside a function called with ||: check each step that matters)
  hf containers copy --job "registry.hf.space/$(echo "$sp" | tr 'A-Z/' 'a-z-'):latest" "$REGISTRY:$tag${TAG_SUFFIX:-}" \
    > "/tmp/images-$m.log" 2>&1 || { echo "$m: copy failed:"; tail -3 "/tmp/images-$m.log"; return 1; }
  echo "$m: $REGISTRY:$tag${TAG_SUFFIX:-} (from $sp, project $REV)"
}

[ $# -gt 0 ] || { sed -n 2,11p "$0"; exit 1; }
fail=0
for m in "$@"; do one "$m" || fail=1; done
exit $fail
