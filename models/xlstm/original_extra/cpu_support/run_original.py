"""Run NX-AI's xLSTM-large code (`../xlstm/xlstm/xlstm_large/`, the 7B model's architecture) on CPU, unchanged.

xLSTM-large calls the mLSTM through `mlstm_kernels` (installed in /opt/original/venv, 2.0.0). Its released config
selects Triton kernels (GPU-only), but mlstm_kernels also ships plain-PyTorch backends for every op it needs:
  - chunkwise (prefill, sequence split into chunks): "chunkwise--native_autograd"
  - sequence (the rest of a prefill shorter than a chunk): "native_sequence__native"
  - step (one token, generation): "native"
`build` selects those (see NATIVE_KERNELS). They are the same mLSTM math as the Triton kernels, in float32.

mlstm_kernels still imports its Triton kernel modules at import time, and triton isn't installed (CPU-only torch).
`load_modules` puts `triton_stand_in/triton` (an import-only stand-in: decorators and placeholders, nothing runs)
in sys.modules just while mlstm_kernels and xlstm import, then takes it out again so torch never sees it.
Run with /opt/original/venv/bin/python.

    from run_original import build, logprobs, generate, save
    model = build(config_kwargs, seed=0)      # xLSTMLargeConfig fields (dict); native kernels, inference mode
    lp = logprobs(model, input_ids)           # [batch, seq, vocab] float32 log-probabilities of the capped logits
    tokens = generate(model, prompt, 20)      # greedy, with the recurrent state (the original's generate_tokens)
    tokens = generate(model, prompt, 20, use_state=False)   # greedy, re-running the whole prefix each step
    save(model, "w.safetensors")              # weights under the original's names

    python run_original.py --config c.json --seed 0 --ids "5,6,7" --out lp.pt

Notes:
  - xLSTMLarge.forward takes token ids [B, S] and no attention mask: there is no padding support.
  - "inference" mode always returns the last states; with return_last_states=True the model returns
    (logits, state), and `state` can be passed back to continue the sequence.
  - The xLSTMLargeConfig dataclass doesn't round qk/v dims (int(embedding_dim * factor)); the released
    config.json is the transformers-format config (hidden size = embedding_dim).
"""

import argparse
import importlib
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
XLSTM = os.path.join(os.path.dirname(HERE), "xlstm")
NATIVE_KERNELS = {
    "chunkwise_kernel": "chunkwise--native_autograd",
    "sequence_kernel": "native_sequence__native",
    "step_kernel": "native",
}


def load_modules():
    """xlstm.xlstm_large.model, with mlstm_kernels imported against the triton stand-in."""
    if "xlstm.xlstm_large.model" in sys.modules:
        return sys.modules["xlstm.xlstm_large.model"]
    # mlstm_kernels decorates some helpers with torch.compile at import, which imports torch._inductor; that probes
    # `import triton` and must see the real absence of triton, so load it before the stand-in is in place.
    torch.compile(lambda x: x)
    importlib.import_module("torch._inductor.runtime.triton_compat")

    sys.path.insert(0, os.path.join(HERE, "triton_stand_in"))
    try:
        importlib.import_module("triton")
        importlib.import_module("triton.language")
        import mlstm_kernels.torch as mk

        # Import every kernel registry now (they import the Triton kernel modules).
        mk.get_available_mlstm_kernels()
        mk.get_available_mlstm_step_kernels()
        mk.get_available_mlstm_sequence_kernels()
        import mlstm_kernels.torch.backend_module  # noqa: F401

        if XLSTM not in sys.path:
            sys.path.insert(0, XLSTM)
        model = importlib.import_module("xlstm.xlstm_large.model")
    finally:
        sys.path.remove(os.path.join(HERE, "triton_stand_in"))
        for name in [n for n in sys.modules if n == "triton" or n.startswith("triton.")]:
            del sys.modules[name]
    return model


def build(config, seed=None, dtype=torch.float32):
    """xLSTMLarge from xLSTMLargeConfig fields (dict), on CPU in `dtype`, eval mode, native mLSTM kernels,
    inference mode (returns (logits, state)). With `seed`, the original's default init (PyTorch's)."""
    m = load_modules()
    fields = {**config, **NATIVE_KERNELS, "mode": "inference", "return_last_states": True}
    if seed is not None:
        torch.manual_seed(seed)
    model = m.xLSTMLarge(m.xLSTMLargeConfig(**fields))
    return model.to(dtype).eval()


@torch.no_grad()
def logprobs(model, ids):
    logits, _ = model(ids)
    return torch.log_softmax(logits.float(), dim=-1)


@torch.no_grad()
def generate(model, prompt, new_tokens, use_state=True):
    """Greedy continuation of `prompt` [B, S]: `new_tokens` ids [B, new_tokens]."""
    if use_state:
        from xlstm.xlstm_large.generate import generate_tokens

        tokens, _ = generate_tokens(llm_forward=model.forward, prefill_tokens=prompt, max_length=new_tokens,
                                    device=str(prompt.device))
        return tokens
    seq = prompt
    for _ in range(new_tokens):
        logits, _ = model(seq)
        seq = torch.cat([seq, logits[:, -1:].argmax(-1)], dim=1)
    return seq[:, prompt.shape[1]:]


def save(model, path):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="json of xLSTMLargeConfig fields")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", help="safetensors under the original's names (default: random init)")
    ap.add_argument("--ids", required=True, help="comma-separated token ids (one row)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model = build(json.load(open(a.config)), seed=a.seed)
    if a.weights:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(a.weights))
    ids = torch.tensor([[int(t) for t in a.ids.split(",")]])
    torch.save({"ids": ids, "logprobs": logprobs(model, ids)}, a.out)
    print("saved", a.out)
