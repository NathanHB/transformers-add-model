"""Refcheck: the Hub remote code (trust_remote_code, its own transformers in the original venv) vs the reference
transformers implementation (the merged PR), same random weights, on the spec's tiny config.

  <original python> refcheck.py orig <original dir> <work dir>   # remote-code model, random weights, log-probs
  <reference python> refcheck.py ref <work dir>                  # load the weights via from_pretrained, compare

The weights go through the reference's own loading path, as the released checkpoint does. Compared: log-probs on
a batch, and on a left-padded batch with its attention_mask (real positions only; default position_ids on both
sides). float64 variant: noise vs semantic check.
"""

import glob
import json
import os
import shutil
import sys

import torch

torch.set_default_dtype(torch.float64)  # float64 everywhere, incl. masks and buffers built from defaults

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "..", f"{os.path.basename(HERE)}.json")))
SEQ, ROWS, PAD, SEED = 64, 2, 9, 0


def batches(vocab):
    g = torch.Generator().manual_seed(SEED)
    ids = torch.randint(3, vocab, (ROWS, SEQ), generator=g)
    padded, mask = ids.clone(), torch.ones_like(ids)
    padded[1, :PAD], mask[1, :PAD] = 0, 0  # row 1 left-padded
    return ids, padded, mask


def logprobs(model, ids, mask=None):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits.double().log_softmax(-1)


def orig(original_dir, work):
    from transformers import AutoConfig, AutoModelForCausalLM

    src = os.path.join(work, "remote")
    os.makedirs(src, exist_ok=True)
    for f in glob.glob(os.path.join(original_dir, "*.py")):
        shutil.copy(f, src)
    real = json.load(open(os.path.join(original_dir, "config.json")))
    json.dump({**SPEC["tiny_config"], "auto_map": real["auto_map"]}, open(os.path.join(src, "config.json"), "w"), indent=1)
    cfg = AutoConfig.from_pretrained(src, trust_remote_code=True)
    cfg._attn_implementation = "eager"
    if os.environ.get("FP64_STRICT") == "1":  # import the remote modules, then give them float64 constants
        AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float64)
        sys.path.insert(0, os.environ["FP64_TOOLS"]); import remote_consts; print("patched", remote_consts.patch())
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float64).eval()
    with torch.no_grad():  # every weight random (norms around 1), so no component is an identity by accident
        for name, p in model.named_parameters():
            p.copy_(1 + 0.1 * torch.randn_like(p) if "norm" in name.lower() else 0.05 * torch.randn_like(p))
    model.save_pretrained(work, safe_serialization=True)
    json.dump(SPEC["tiny_config"], open(os.path.join(work, "config.json"), "w"), indent=1)  # the reference reads this
    ids, padded, mask = batches(cfg.vocab_size)
    torch.save({"ids": ids, "padded": padded, "mask": mask, "lp": logprobs(model, ids),
                "lp_padded": logprobs(model, padded, mask)}, os.path.join(work, "original.pt"))
    print(f"original: {type(model).__name__}, {sum(p.numel() for p in model.parameters()):,} params")


def ref(work):
    from transformers import AutoModelForCausalLM

    if os.environ.get("FP64_STRICT") == "1":  # the reference's float32 RoPE constants become float64 too
        import transformers.modeling_rope_utils  # noqa: F401
        sys.path.insert(0, os.environ["FP64_TOOLS"]); import remote_consts
        print("patched", remote_consts.patch(("transformers.modeling_rope_utils", "transformers.models.minicpm3")))
    model = AutoModelForCausalLM.from_pretrained(work, dtype=torch.float64, attn_implementation="eager").eval()
    o = torch.load(os.path.join(work, "original.pt"))
    batch = (logprobs(model, o["ids"]) - o["lp"]).abs().max().item()
    padded = (logprobs(model, o["padded"], o["mask"]) - o["lp_padded"]).abs()
    pad_real = padded[o["mask"].bool()].max().item()
    print(f"{type(model).__name__}: max |logprob diff| batch {batch:.3g}, left-padded batch (real positions) {pad_real:.3g}")
    print("PASS" if max(batch, pad_real) < 1e-4 else "FAIL")


if __name__ == "__main__":
    orig(*sys.argv[2:4]) if sys.argv[1] == "orig" else ref(sys.argv[2])
