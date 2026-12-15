#!/bin/bash
# Run an agent on the benchmark on HF Jobs: ./launch.sh <dataset-id> [model]
#
# Harbor clones the tasks from the dataset repo and runs each in an HF sandbox (its prebuilt image), one HF job per
# sandbox flavor: CPU tasks on cpu-upgrade, GPU tasks on the GPU their spec names (models/<m>.json "gpu.flavor").
# Trials (traces, grader logs, rewards) are written to the bucket, at <run>-<flavor>/.
#
# Env: RUN (run name, default <model>-<date>), TASKS (default: all), BUCKET (default SaylorTwift/transformers-model-envs-jobs),
#      CONC (concurrent trials per job, default 8). The job gets your HF token (`hf auth login`): it creates the
#      sandboxes and pays for the model, called through the HF router.
set -eu
cd "$(dirname "$0")"
DATASET=${1:?Usage: ./launch.sh <dataset-id> [model]}
MODEL=${2:-moonshotai/Kimi-K3.1-Pro}
RUN=${RUN:-$(basename "$MODEL" | tr 'A-Z.' 'a-z-')-$(date +%Y%m%d-%H%M)}
BUCKET=${BUCKET:-SaylorTwift/transformers-model-envs-jobs}

# one line per sandbox flavor: "<flavor> -i <task> -i <task> ..."
python3 - ${TASKS:-} <<'EOF' |
import glob, json, os, sys
tasks = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob("models/*.json"))
groups = {}
for m in tasks:
    g = json.load(open(f"models/{m}.json")).get("gpu")
    groups.setdefault("cpu-upgrade" if g is None else g.get("flavor", "rtx-pro-6000"), []).append(m)
for f, ms in groups.items():
    print(f, *(f"-i {m}" for m in ms))
EOF
while read -r FLAVOR INCLUDE; do
  # GPU tasks ask for a GPU (gpus = 1), which hf-sandbox can't allocate: the flavor has it (--override-gpus 0)
  hf jobs run --detach --timeout 24h --secrets HF_TOKEN --volume "hf://buckets/$BUCKET:/data" \
    --label project=transformers-add-model --label run="$RUN-$FLAVOR" python:3.12 bash -c "
apt-get update -qq && apt-get install -y -qq git-lfs > /dev/null && git lfs install > /dev/null &&  # the fixtures are LFS files
pip install -q 'harbor[hf-sandbox]==0.27.0' &&
harbor run --repo https://huggingface.co/datasets/$DATASET -p . $INCLUDE \
  --env hf-sandbox --ek flavor=$FLAVOR --override-gpus 0 \
  -a pi -m openai/$MODEL --ak model_api=openai-completions --ak context_window=1048576 --ak max_output_tokens=128000 \
  --ae OPENAI_API_KEY=\$HF_TOKEN --ae OPENAI_BASE_URL=https://router.huggingface.co/v1 \
  --jobs-dir /data --job-name $RUN-$FLAVOR --n-concurrent ${CONC:-8} -y" < /dev/null  # (stdin: the loop's)
  echo "$RUN-$FLAVOR: ${INCLUDE//-i /}"
done
