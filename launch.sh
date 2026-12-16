#!/bin/bash
# Run an agent on the benchmark: ./launch.sh [model]
# One HF job per sandbox flavor. Results go to the bucket, in <run>-<flavor>/.
set -eu

DATASET=${1:?Usage: ./launch.sh <dataset-id> [model]}
MODEL=${2:-moonshotai/Kimi-K3.1-Pro}
RUN=${RUN:-run-$(date +%Y%m%d-%H%M)}

launch() {
  flavor=$1; shift
  tasks=""
  for t in "$@"; do tasks="$tasks -i $t"; done

  hf jobs run --detach --timeout 24h \
    --secrets HF_TOKEN \
    --volume "hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data" \
    -- cr.hf.co/saylortwift/harbor \
    harbor run \
      --repo https://huggingface.co/datasets/SaylorTwift/transformers-add-model -p . $tasks \
      --env hf-sandbox --ek flavor=$flavor \
      -a pi --ak skip_install=true -m huggingface/$MODEL \
      --jobs-dir /data --job-name transformer-add-model-$RUN-$flavor --debug -y
}

# TODO: open a PR in harbor to allow specifying multiple env flavor for a benchmark
launch cpu-upgrade  axk1 deepseek_v2 ernie4_5_moe glm hyperclovax lfm3 youtu
launch rtx-pro-6000 bailing_hybrid blt deepseek_v3 deepseek_v32 deepseek_v4 hunyuan_v1_moe kimi_linear lfm2 \
                    longcat_flash mimo_v2_flash minicpm3 minimax nanochat nemotron_h olmo_1124 solar_open xlstm
launch h200         cwm hrm_text
launch a10g-large   phimoe
