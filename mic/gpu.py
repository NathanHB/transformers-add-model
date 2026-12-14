"""GPU variants of the MIC envs: CUDA torch and the originals' real GPU kernels, no CPU stand-ins.

  python mic/gpu.py env <model>...      # .cache/mic-gpu/env/<m> (build context) -> private Space <m>-sandbox-gpu
  python mic/gpu.py status <model>...   # Space build stage
  python mic/gpu.py task <model>...     # .cache/mic-tasks-gpu/<m> from .cache/mic-tasks-published/<m>

The shared images and tasks/ stay untouched. Grading still runs on CPU (verify.sh sets CUDA_VISIBLE_DEVICES="").
The sandbox gets the GPU and its driver from the flavor (checked: nvidia-smi and /dev/nvidia0 appear in any image);
the image only needs CUDA builds of torch. Launch with ./launch.sh.
"""
import io
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = os.environ.get("SPACE_OWNER", "SaylorTwift")
CUDA = "cu128"
# torch builds per env where cu128 doesn't fit: torch 2.5.1 has no cu128 build; HRM-Text's FA3 wheel is for torch 2.12 + cu130
CUDA_OF = {"olmo_1124": "cu124", "hrm_text": "cu130", "sarvam_mla": "cu132", "kimi_linear": "cu130", "bailing_hybrid": "cu130",
           "deepseek_v3": "cu126", "mimo_v2_flash": "cu130", "minicpm3": "cu130",
           "phimoe": "cu124"}  # torch 2.4.1: cu124 at most  # torch 2.15: cu132 only
VENV = "uv pip install -q -p /opt/original/venv/bin/python"
GH = "https://github.com"
# What each original needs beyond CUDA torch (in /opt/original/venv). Prebuilt wheels only: no compiling in the build.
KERNELS = {
    "nemotron_h": [  # torch 2.10: mamba_ssm's triton ops and causal_conv1d's CUDA op, as the remote code imports them
        f"{VENV} einops ninja packaging"
        f" {GH}/state-spaces/mamba/releases/download/v2.3.2.post1/"
        "mamba_ssm-2.3.2.post1+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        f" {GH}/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        "causal_conv1d-1.7.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    ],
    "blt": [  # torch 2.8: xformers 0.0.32.post2 is the release built for it
        f"{VENV} xformers==0.0.32.post2 --index-url https://download.pytorch.org/whl/{CUDA}",
    ],
    "xlstm": [],  # CUDA torch brings triton, which mlstm_kernels' triton kernels need
    "olmo_1124": [  # OLMo's attention uses flash_attn when its config sets flash_attention (torch 2.5.1: FA 2.7.0.post2)
        f"{VENV} {GH}/Dao-AILab/flash-attention/releases/download/v2.7.0.post2/"
        "flash_attn-2.7.0.post2+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl",
    ],
    "nanochat": [],  # plain torch
    "hrm_text": [  # FlashAttention 3 (flash_attn_interface), Hopper only: the sandbox runs on h200 (LAUNCH_FLAVOR)
        f"{VENV} {GH}/windreamer/flash-attention3-wheels/releases/download/2026.06.09-20ddfb1/"
        "flash_attn_3-3.0.0%2B20260609.cu130torch2120cxx11abitrue.bc58ab-cp310-abi3-linux_x86_64.whl",
    ],
    "hunyuan_v1_moe": [],  # plain torch
    "longcat_flash": [], "sarvam_mla": [], "solar_open": [],
    # the remote code imports fla (flash-linear-attention's kernels: Triton, GPU only), the versions its stand-in follows
    "kimi_linear": [f"{VENV} einops fla-core==0.4.0"],
    "bailing_hybrid": [f"{VENV} einops fla-core==0.5.2"],
    "deepseek_v3": [], "minimax_m2": [], "minicpm3": [],
    # DeepSeek's inference code: tilelang FP8/FP4 kernels (JIT-compiled: the CUDA 13 compiler from pip, tilelang's `nvcc`
    # extra; the image has g++) and fast_hadamard_transform (wheels up to torch 2.10: ORIGINAL_TORCH). tilelang 0.1.8
    # breaks with today's apache-tvm-ffi: the one of its release (0.1.8.post2). Tested on an RTX PRO 6000 and an H200.
    # --no-deps + their other requirements listed: the venv uses the system torch (uv resolves a venv without the
    # system packages, so `torch` as a dependency pulled a second, newer torch the hadamard wheel isn't built for)
    "deepseek_v4": [f"{VENV} --no-deps tilelang==0.1.8 apache-tvm-ffi==0.1.8.post2 torch-c-dlpack-ext transformers==5.0.0"
                    f" {GH}/Dao-AILab/fast-hadamard-transform/releases/download/v1.1.0.post2/"
                    "fast_hadamard_transform-1.1.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
                    f" && {VENV} cloudpickle ml-dtypes 'numpy>=1.23.5' psutil 'tqdm>=4.62.3' 'typing-extensions>=4.10.0'"
                    " 'z3-solver>=4.13.0,<4.15.5' filelock 'huggingface-hub>=1.3.0,<2.0' packaging pyyaml regex"
                    " 'tokenizers>=0.22.0,<=0.23.0' typer-slim 'safetensors>=0.4.3' 'nvidia-cuda-nvcc>=13.0.48'"
                    " 'nvidia-cuda-cccl>=13.0.50'",
                    # the venv uses the system torch: its CUDA libraries (pip's nvidia/*/lib) on the linker path for tilelang
                    "ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig"],
    # tilelang 0.1.6.post1: DeepSeek's own fix (deepseek-ai/DeepSeek-V3.2-Exp#34, for #48: 0.1.6 reads an empty compute
    # capability once torch is loaded, "stod"); it looks for the toolkit in /usr/local/cuda: the pip CUDA 13 one, with the
    # version file TVM reads. Tested on an RTX PRO 6000 (prefill + cached decode).
    "deepseek_v32": [f"{VENV} --no-deps tilelang==0.1.6.post1 transformers==4.56.2"
                     f" {GH}/Dao-AILab/fast-hadamard-transform/releases/download/v1.1.0.post2/"
                     "fast_hadamard_transform-1.1.0+cu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
                     f" && {VENV} 'Cython>=3.0.0' 'numpy>=1.23.5' 'tqdm>=4.62.3' 'typing_extensions>=4.10.0' cloudpickle"
                     " ml_dtypes psutil filelock 'huggingface-hub>=0.34.0,<1.0' packaging pyyaml regex requests"
                     " 'tokenizers>=0.22.0,<=0.23.0' 'safetensors>=0.4.3' 'nvidia-cuda-nvcc>=13' 'nvidia-cuda-cccl>=13'",
                     "C=/opt/original/venv/lib/python3.12/site-packages/nvidia/cu13 && ln -sfn $C /usr/local/cuda"
                     " && V=$($C/bin/nvcc --version | grep -oE 'release [0-9.]+' | cut -d' ' -f2)"
                     " && echo \"CUDA Version $V.0\" > $C/version.txt",
                     "ls -d /usr/local/lib/python3.12/site-packages/nvidia/*/lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig"],
    "mimo_v2_flash": [  # upstream ran its attention with flash-attn 2 (its eager path passes an argument it can't take);
        # no FA2 CUDA wheel for torch 2.12, so the original venv gets torch 2.8 (ORIGINAL_TORCH) and FA 2.8.3
        f"{VENV} {GH}/Dao-AILab/flash-attention/releases/download/v2.8.3/"
        "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    ],
    "minimax": [  # torch 2.7.0: its softmax-attention layers always take the flash-attn 2 path
        f"{VENV} {GH}/Dao-AILab/flash-attention/releases/download/v2.8.3/"
        "flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    ],  # plain torch (no kernels the remote code needs)
    # CWM's requirements.txt: torch 2.7.1 (ORIGINAL_TORCH), xformers 0.0.31.post1 (its fastgen forward calls
    # fmha.flash3.mha_fwd: FlashAttention 3, Hopper only -> h200) and moodist 0.5.1 (imported by cwm.common)
    "cwm": [f"{VENV} xformers==0.0.31.post1 --index-url https://download.pytorch.org/whl/{CUDA}",
            f"{VENV} moodist==0.5.1"],
    # torch 2.4.1: the remote code imports flash_attn at module level (FA2 when configured; eager otherwise)
    "phimoe": [f"{VENV} --no-deps {GH}/Dao-AILab/flash-attention/releases/download/v2.7.0.post2/"
               "flash_attn-2.7.0.post2+cu12torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"],
    "lfm2": [  # torch 2.7.1: the remote code's conv fast path on CUDA (causal_conv1d_fn / _update)
        f"{VENV} {GH}/Dao-AILab/causal-conv1d/releases/download/v1.5.2/"
        "causal_conv1d-1.5.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl",
    ],
}
# Sandbox flavor per env when the default can't run the original: FA3 needs Hopper; torch 2.4 (phimoe) has no
# Blackwell build (cu124 at most), so not the RTX PRO 6000: an A10G (Ampere), large for its 46 GB of RAM
LAUNCH_FLAVOR = {"hrm_text": "h200", "cwm": "h200", "phimoe": "a10g-large", "deepseek_v4": "rtx-pro-6000", "deepseek_v32": "rtx-pro-6000"}  # v4: the cheapest GPU its FP8/FP4 kernels ran on
# Original venv torch for the GPU image, where the env's pin can't run the original's GPU kernels: mlstm_kernels 2.0.0's
# Triton code doesn't compile with torch 2.7.1's Triton 3.3 (tuple unpacking of tl.max); torch 2.5.1 brings Triton 3.1.
ORIGINAL_TORCH = {
    "deepseek_v32": [("torch==2.12.0 torchvision --index-url https://download.pytorch.org/whl/cu128",
                      "torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128"),
                     ("torchaudio==2.12.0", "torchaudio==2.10.0"),
                     (f"RUN uv venv -q -p 3.12 /opt/original/venv \\\n && {VENV} torch==2.12.0 --index-url https://download.pytorch.org/whl/{CUDA} \\\n",
                      "RUN uv venv -q -p 3.12 --system-site-packages /opt/original/venv \\\n")],
    # one torch for both envs (2 CUDA torches + the CUDA 13 compiler made the image too big to push: OOMKilled): the
    # agent's at 2.10 too, and the original's venv sees the system packages, with its own transformers (DeepSeek's
    # requirements: transformers>=5.0.0) ahead of the agent's editable one
    "deepseek_v4": [("torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128",
                     "torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128"),
                    ("torchaudio==2.11.0", "torchaudio==2.10.0"),
                    (f"RUN uv venv -q -p 3.12 /opt/original/venv \\\n && {VENV} torch==2.11.0 --index-url https://download.pytorch.org/whl/{CUDA} \\\n",
                     "RUN uv venv -q -p 3.12 --system-site-packages /opt/original/venv \\\n")],
    "mimo_v2_flash": [(f"{VENV} torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130",
                       f"{VENV} torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128")],
    # one torch 2.4.1 for both envs (the same version): two CUDA torches made the image fail to push; the venv sees
    # the system packages, with its own transformers 4.43.3 ahead of the agent's editable one
    "phimoe": [(f"RUN uv venv -q -p 3.12 /opt/original/venv \\\n && {VENV} torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124 \\\n",
                "RUN uv venv -q -p 3.12 --system-site-packages /opt/original/venv \\\n")],
    "cwm": [(f"{VENV} torch==2.8.0 --index-url https://download.pytorch.org/whl/{CUDA}",
             f"{VENV} torch==2.7.1 --index-url https://download.pytorch.org/whl/{CUDA}")],
    "xlstm": [(f"{VENV} torch==2.7.1 --index-url https://download.pytorch.org/whl/{CUDA}",
               f"{VENV} torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124")],
}
# Env helpers the GPU images drop (paths under environment/original): CPU stand-ins and CPU runners, and hunyuan's
# behaviour patch (obsolete: the reference keeps the original's expert capacity)
HELPERS = {"nemotron_h": ["cpu_support"], "blt": ["cpu_support"], "xlstm": ["cpu_support"], "hrm_text": ["cpu_support"],
           "olmo_1124": ["run_original.py"], "nanochat": ["runner"], "hunyuan_v1_moe": ["no_capacity_drop.py"],
           "lfm2": ["mask_conv_padding.py"], "kimi_linear": ["cpu_support"], "bailing_hybrid": ["cpu_support"],
           "minimax": ["cpu_support"], "mimo_v2_flash": ["cpu_support"],
           "deepseek_v4": ["cpu_support"], "deepseek_v32": ["cpu_support"], "cwm": ["cpu_support"], "phimoe": ["cpu_support"]}
# Hub release files (no weights) shipped next to a GitHub original, when the release format isn't the repo's own:
# env -> (repo, revision, dir under environment/original)
HUB_FILES = {"cwm": ("facebook/cwm", "35e58094e55ce5e200f8e858bc9209f7ad32bd8a", "cwm-hf")}
CARD = """---
title: {m} GPU task image
sdk: docker
app_port: 7860
pinned: false
---
GPU image of the `{m}` task (MIC experiment): CUDA torch and the original's GPU kernels. Private.
"""


def space_id(m):
    return f"{OWNER}/{m.replace('_', '-')}-sandbox-gpu"


def dockerfile(m):
    d = open(os.path.join(ROOT, "tasks", m, "environment", "Dockerfile")).read()
    n = d.count("download.pytorch.org/whl/cpu")
    d = d.replace("download.pytorch.org/whl/cpu", f"download.pytorch.org/whl/{CUDA_OF.get(m, CUDA)}")
    assert n >= 2, f"{m}: expected CPU torch installs to swap, found {n}"
    extra = "".join(f"RUN {c}\n" for c in KERNELS[m])
    anchor = "# Tools: a standalone copy"
    assert anchor in d, m
    d = d.replace(anchor, extra + anchor, 1)
    for a, b in ORIGINAL_TORCH.get(m, []):
        assert a in d, (m, a)
        d = d.replace(a, b)
    # sanity line: fails the build if the original venv can't import torch (CUDA availability is only checkable at run)
    d += '\nRUN /opt/original/venv/bin/python -c "import torch; print(torch.__version__, torch.__file__)"\n'
    return d + 'CMD ["python", "-m", "http.server", "7860"]\n'


def build_env(m):
    src, dst = os.path.join(ROOT, "tasks", m, "environment"), os.path.join(ROOT, ".cache", "mic-gpu", "env", m)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Dockerfile"))
    for h in HELPERS.get(m, []):
        q = os.path.join(dst, "original", h)
        shutil.rmtree(q) if os.path.isdir(q) else os.remove(q)
    if m in HUB_FILES:
        from huggingface_hub import HfApi, hf_hub_download

        repo, rev, sub = HUB_FILES[m]
        os.makedirs(os.path.join(dst, "original", sub))
        for f in HfApi().list_repo_files(repo, revision=rev):
            if not f.endswith(".safetensors") and f != ".gitattributes":
                shutil.copy(hf_hub_download(repo, f, revision=rev), os.path.join(dst, "original", sub, f))
    open(os.path.join(dst, "Dockerfile"), "w").write(dockerfile(m))
    open(os.path.join(dst, "README.md"), "w").write(CARD.format(m=m))
    return dst


def create(api, m):
    dst = build_env(m)
    sid = space_id(m)
    api.create_repo(sid, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    api.upload_folder(folder_path=dst, repo_id=sid, repo_type="space", commit_message=f"{m} GPU env image",
                      delete_patterns=["*"])
    print(f"{m} -> hf.co/spaces/{sid}")


GPU_LINE = "the sandbox has one NVIDIA GPU; grading runs on CPU"
RUN_LINE = "Run the original with `/opt/original/venv/bin/python` (it has its dependencies, GPU kernels included)."


def instruction(m, text):
    t = text.replace("CPU-only torch, no GPU", GPU_LINE)
    assert GPU_LINE in t, m
    t = re.sub(r" Its GPU kernels have CPU stand-ins in `/app/original/cpu_support/` \(read `nemotron_h_cpu\.py`\);"
               r" run the remote code with `/opt/original/venv/bin/python` \(`trust_remote_code=True`\)\.",
               " Run the remote code with `/opt/original/venv/bin/python` (`trust_remote_code=True`).", t)
    t = re.sub(r" `/app/original/[\w/]*run_original\.py` runs the original on CPU with"
               r" `/opt/original/venv/bin/python`\.", " " + RUN_LINE, t)
    t = t.replace(" `/app/original/mask_conv_padding.py` patches the remote model that way for comparisons.", "")
    for h in ["cpu_support", "stand-in", "run_original", "no_capacity_drop", "mask_conv_padding"]:
        assert h not in t, (m, h)
    return t


def build_task(m):
    src = os.path.join(ROOT, ".cache", os.environ.get("MIC_TASKS_SRC", "mic-tasks-v2"), m)
    dst = os.path.join(ROOT, ".cache", "mic-tasks-gpu", m)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    env = build_env(m)  # the sandbox as the GPU image has it (the explorer's sandbox view reads environment/)
    shutil.rmtree(os.path.join(dst, "environment"))
    shutil.copytree(env, os.path.join(dst, "environment"), ignore=shutil.ignore_patterns("README.md"))
    # the current in-task grader script (the published copies of the first envs predate its converter-error fix)
    shutil.copy(os.path.join(ROOT, "task-template", "tests", "mic", "mic_verify.sh"), os.path.join(dst, "tests", "mic", "mic_verify.sh"))
    # Existing models' tests see the GPU: the image's torch is a CUDA build, and some tests' setup asks CUDA for the
    # device (testing_utils.get_device_properties -> torch.cuda.get_device_capability), which raises with the GPU hidden.
    # Everything else in grading stays on CPU (CUDA_VISIBLE_DEVICES="").
    v = os.path.join(dst, "tests", "verify.sh")
    vs = open(v).read()
    reg = 'run regression budget "${REGRESSION_BUDGET:-1200}" "$PY" -m pytest $REGRESSION'
    assert vs.count(reg) == 1, m
    open(v, "w").write(vs.replace(reg, 'run regression budget "${REGRESSION_BUDGET:-1200}" env -u CUDA_VISIBLE_DEVICES "$PY" -m pytest $REGRESSION'))
    p = os.path.join(dst, "instruction.md")
    t = instruction(m, open(p).read())
    open(p, "w").write(t)
    print(f"{m} -> {dst}")


def main(cmd, envs):
    if cmd == "task":
        for m in envs:
            build_task(m)
        return
    if cmd == "flavor":  # launch.sh: the env's sandbox flavor, empty for the default
        for m in envs:
            print(m, LAUNCH_FLAVOR.get(m, "default"))
        return
    if cmd == "dockerfile":
        for m in envs:
            print(dockerfile(m))
        return
    from huggingface_hub import HfApi

    api = HfApi()
    for m in envs:
        if cmd == "env":
            create(api, m)
        else:
            rt = api.get_space_runtime(space_id(m))
            current = rt.raw.get("sha") == api.space_info(space_id(m)).sha
            print(f"{m} {rt.stage}{'' if current else '_STALE'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
