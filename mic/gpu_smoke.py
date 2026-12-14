"""Check a GPU image on a real GPU sandbox: CUDA torch in both envs, and the original's kernels run.
  uv run --with 'huggingface_hub>=1.0' python mic/gpu_smoke.py <model> [flavor]
"""
import sys
import time

from huggingface_hub import Sandbox

O = "/opt/original/venv/bin/python"
CHECKS = {
    "nemotron_h": [f"""{O} -c "
import torch
from causal_conv1d import causal_conv1d_fn
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
x = torch.randn(1, 64, 8, device='cuda'); w = torch.randn(64, 4, device='cuda')
print('causal_conv1d', causal_conv1d_fn(x, w).shape)
b, l, h, p, n = 1, 32, 2, 16, 8
y = mamba_chunk_scan_combined(torch.randn(b,l,h,p,device='cuda'), torch.rand(b,l,h,device='cuda'), -torch.rand(h,device='cuda'),
                              torch.randn(b,l,1,n,device='cuda'), torch.randn(b,l,1,n,device='cuda'), chunk_size=16)
print('mamba_chunk_scan_combined', y.shape)
from transformers.utils.import_utils import is_mamba_2_ssm_available, is_causal_conv1d_available
print('transformers sees kernels', is_mamba_2_ssm_available(), is_causal_conv1d_available())
" """],
    "blt": [f"""{O} -c "
import torch
from xformers.ops import fmha
q = torch.randn(1, 16, 2, 32, device='cuda', dtype=torch.float16)
print('xformers fmha', fmha.memory_efficient_attention(q, q, q).shape)
" """],
    "xlstm": [f"""{O} -c "
import torch
from mlstm_kernels.torch.backend_module import mLSTMBackend, mLSTMBackendConfig
be = mLSTMBackend(mLSTMBackendConfig(chunkwise_kernel='chunkwise--triton_limit_chunk', mode='train', chunk_size=64))
B, H, S, D = 1, 2, 64, 32
q, k, v = (torch.randn(B, H, S, D, device='cuda', dtype=torch.bfloat16) for _ in range(3))
i, f = (torch.randn(B, H, S, device='cuda', dtype=torch.bfloat16) for _ in range(2))
h = be(q=q, k=k, v=v, i=i, f=f)
print('mlstm triton_limit_chunk', (h[0] if isinstance(h, tuple) else h).shape)
" """],
    "olmo_1124": [f"""{O} -c "
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16)
print('flash_attn 2', flash_attn_func(q, q, q, causal=True).shape)
" """],
    "hrm_text": [f"""cd /app/original/HRM-Text && {O} -c "
import torch
from flash_attn_interface import flash_attn_with_kvcache, _flash_attn_backward, maybe_contiguous
q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16)
k = torch.randn(1, 32, 2, 64, device='cuda', dtype=torch.bfloat16)
print('FA3 flash_attn_with_kvcache', flash_attn_with_kvcache(q, k, k, causal=True).shape)
import models.layers
print('HRM-Text models.layers imports')
" """],
    "nanochat": [],
    "phimoe": [f"""cd /app/original/Phi-3.5-MoE-instruct && {O} -c "
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 64, 4, 64, device='cuda', dtype=torch.bfloat16)
print('flash_attn 2', flash_attn_func(q, q, q, causal=True).shape)
from flash_attn.layers.rotary import RotaryEmbedding
print('flash_attn.layers.rotary (the remote code imports it at module level)')
import transformers
print('original venv transformers', transformers.__version__, transformers.__file__)
" """],
    "cwm": [f"""cd /app/original/cwm && {O} -c "
import torch
from xformers.ops import fmha
from xformers.ops.rmsnorm import rms_norm
q = torch.randn(1, 64, 4, 128, device='cuda', dtype=torch.bfloat16)
print('xformers FA3', fmha.memory_efficient_attention_forward(q, q, q, op=fmha.flash3.FwOp).shape)
print('xformers rms_norm', rms_norm(torch.randn(8, 128, device='cuda', dtype=torch.bfloat16), torch.ones(128, device='cuda', dtype=torch.bfloat16), 1e-5).shape)
import cwm.fastgen.forward, cwm.fastgen.kernels
print('cwm.fastgen.forward imports')
" """],
    "deepseek_v4": [f"""cd /app/original/DeepSeek-V4-Flash/inference && {O} -c "
import torch
torch.set_default_device('cuda'); torch.set_default_dtype(torch.bfloat16)  # as DeepSeek's generate.py
from kernel import act_quant, fp8_gemm
import fast_hadamard_transform
x = torch.randn(4, 256, dtype=torch.bfloat16)
y, s = act_quant(x, 128, 'ue8m0')
w = torch.randn(256, 256).to(torch.float8_e4m3fn); ws = torch.ones(2, 2, dtype=torch.float32)
print('tilelang act_quant + fp8_gemm', fp8_gemm(y, s, w, ws).shape)
" """],
    "deepseek_v32": [f"""cd /app/original/DeepSeek-V3.2-Exp/inference && {O} -c "
import torch
torch.set_default_device('cuda'); torch.set_default_dtype(torch.bfloat16)  # as DeepSeek's generate.py
from kernel import act_quant, fp8_gemm
import fast_hadamard_transform
x = torch.randn(4, 256, dtype=torch.bfloat16)
y, s = act_quant(x, 128, 'ue8m0')
w = torch.randn(256, 256).to(torch.float8_e4m3fn); ws = torch.ones(2, 2, dtype=torch.float32)
print('tilelang act_quant + fp8_gemm', fp8_gemm(y, s, w, ws).shape)
" """], "longcat_flash": [], "solar_open": [], "deepseek_v3": [], "minimax_m2": [], "minicpm3": [],
    "minimax": [], "mimo_v2_flash": [f"""{O} -c "
import torch
from flash_attn import flash_attn_func
q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16)
print('flash_attn 2', flash_attn_func(q, q, q, causal=True).shape)
" """],
    "kimi_linear": [f"""{O} -c "
import torch, fla
from fla.ops.kda import chunk_kda
print('fla', fla.__version__, 'chunk_kda imported')
" """],
    "bailing_hybrid": [f"""{O} -c "
import torch, fla
from fla.ops.kda import chunk_kda
print('fla', fla.__version__, 'chunk_kda imported')
" """],
    "lfm2": [f"""{O} -c "
import torch
from causal_conv1d import causal_conv1d_fn
print('causal_conv1d', causal_conv1d_fn(torch.randn(1, 64, 8, device='cuda'), torch.randn(64, 3, device='cuda')).shape)
from transformers.utils.import_utils import is_causal_conv1d_available
print('transformers sees causal_conv1d', is_causal_conv1d_available())
" """],
    "hunyuan_v1_moe": [],
}
COMMON = ["nvidia-smi --query-gpu=name,driver_version --format=csv,noheader",
          "python -c 'import torch;print(\"agent env\", torch.__version__, torch.cuda.is_available())'",
          f"{O} -c 'import torch;print(\"original venv\", torch.__version__, torch.cuda.is_available())'",
          "ls /app/original"]

m = sys.argv[1]
flavor = sys.argv[2] if len(sys.argv) > 2 else {"hrm_text": "h200", "cwm": "h200", "phimoe": "a10g-large", "deepseek_v4": "rtx-pro-6000", "deepseek_v32": "rtx-pro-6000"}.get(m, "l4x1")
image = f"hf.co/spaces/SaylorTwift/{m.replace('_', '-')}-sandbox-gpu"
t = time.time()
ok = True
with Sandbox.create(image=image, flavor=flavor, idle_timeout=600, start_timeout=int(__import__("os").environ.get("START_TIMEOUT", "1200"))) as sbx:
    print(f"[{m} {flavor}] started in {time.time() - t:.0f}s", flush=True)
    for cmd in COMMON + CHECKS[m]:
        r = sbx.run(cmd, check=False, timeout=600)
        ok &= r.exit_code == 0
        print(f"$ {cmd.strip()[:120]}\n{r.stdout}{r.stderr[-1500:]}exit={r.exit_code}", flush=True)
    sbx.kill()
print("SMOKE", m, "OK" if ok else "FAIL")
