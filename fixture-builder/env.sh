# source fixture-builder/env.sh: quiet, offline, single-threaded (like verify.sh) for every fixture-builder run
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false PYTHONWARNINGS=ignore
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
