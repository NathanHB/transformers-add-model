#!/bin/bash
# Run an agent on the benchmark: ./launch.sh <dataset-id> [model]
# One HF job per sandbox flavor. Results go to the bucket, in <run>-<flavor>/.
set -eu

DATASET=${1:?Usage: ./launch.sh <dataset-id> [model]}
MODEL=${2:-moonshotai/Kimi-K3.1-Pro}
RUN=${RUN:-run-$(date +%Y%m%d-%H%M)}
BUCKET=SaylorTwift/transformers-model-envs-jobs

launch() {
  flavor=$1; shift
  tasks=""
  for t in "$@"; do tasks="$tasks -i $t"; done

  hf jobs run --detach --timeout 24h \
    --secrets HF_TOKEN \
    --volume "hf://buckets/$BUCKET:/data" \
    python:3.12 bash -c "
      apt-get update -qq && apt-get install -y -qq git-lfs && git lfs install
      pip install 'harbor[hf-sandbox]==0.27.0'
      harbor run \
        --repo https://huggingface.co/datasets/$DATASET -p . $tasks \
        --env hf-sandbox --ek flavor=$flavor --override-gpus 0 \
        -a pi -m openai/$MODEL \
        --ak model_api=openai-completions --ak context_window=1048576 --ak max_output_tokens=128000 \
        --ae OPENAI_API_KEY=\$HF_TOKEN --ae OPENAI_BASE_URL=https://router.huggingface.co/v1 \
        --jobs-dir /data --job-name $RUN-$flavor -y
    "
}

launch cpu-upgrade  axk1 deepseek_v2 ernie4_5_moe glm hyperclovax lfm3 youtu
launch rtx-pro-6000 bailing_hybrid blt deepseek_v3 deepseek_v32 deepseek_v4 hunyuan_v1_moe kimi_linear lfm2 \
                    longcat_flash mimo_v2_flash minicpm3 minimax nanochat nemotron_h olmo_1124 solar_open xlstm
launch h200         cwm hrm_text
launch a10g-large   phimoe
