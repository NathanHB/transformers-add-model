#!/bin/bash
# Build each task's sandbox image and push it to the registry: ./images.sh <model> [model ...]
# One HF job per model (kaniko, no Docker daemon), building <model>/environment of the published dataset
# and pushing it to the image its task.toml names. Publish the task first.
set -eu

DATASET=SaylorTwift/transformers-add-model

build() {
  m=$1
  hf jobs run --detach --flavor cpu-upgrade --timeout 6h \
    --secrets HF_TOKEN \
    --volume "hf://datasets/$DATASET:/ctx" \
    -- gcr.io/kaniko-project/executor:debug \
    sh -c '
      image=$(grep "^docker_image" /ctx/'$m'/task.toml | cut -d\" -f2)
      auth=$(printf "SaylorTwift:%s" "$HF_TOKEN" | base64 | tr -d "\n")
      mkdir -p /kaniko/.docker
      echo "{\"auths\":{\"cr.hf.co\":{\"auth\":\"$auth\"}}}" > /kaniko/.docker/config.json
      /kaniko/executor --context dir:///ctx/'$m'/environment --destination $image'
}

[ $# -gt 0 ] || { echo "Usage: ./images.sh <model> [model ...]"; exit 1; }
for m in "$@"; do build "$m"; done
