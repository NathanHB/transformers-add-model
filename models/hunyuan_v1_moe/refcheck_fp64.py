"""Refcheck: the Hub remote code (trust_remote_code) vs the reference transformers implementation (merged PR,
+ reference_fix.patch if any), same random weights, on the spec's tiny config.

  <original python> refcheck.py orig <original dir> <work dir>   # remote code: random weights + log-probs
  <reference python> refcheck.py ref <work dir>                  # PYTHONPATH=<merged tree>/src: load, compare

The remote code's checkpoint goes through the reference's own loading path (conversion mapping), as the released
checkpoint does. Pass: max |logprob diff| < 1e-4 on an unpadded batch and on the real positions of a left-padded
row (default positions, attention_mask only), both with eager attention.
"""

import glob
import json
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.basename(HERE)
SPEC = json.load(open(os.path.join(HERE, "..", f"{MODEL}.json")))
SEQ, ROWS, PAD, SEED = 48, 2, 13, 0


def inputs(vocab):
    g = torch.Generator().manual_seed(SEED)
    ids = torch.randint(3, vocab, (ROWS, SEQ), generator=g)
    padded, mask = ids.clone(), torch.ones_like(ids)
    padded[1, :PAD], mask[1, :PAD] = 0, 0  # row 1 left-padded
    return ids, padded, mask


def logprobs(model, ids, mask=None):
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    return torch.log_softmax(out.logits.float(), dim=-1)


def orig(original_dir, work):
    from transformers import AutoConfig, AutoModelForCausalLM

    os.makedirs(work, exist_ok=True)
    for f in glob.glob(f"{original_dir}/*.py"):
        shutil.copy(f, work)
    cfg = dict(SPEC["tiny_config"], auto_map=json.load(open(f"{original_dir}/config.json"))["auto_map"])
    json.dump(cfg, open(f"{work}/config.json", "w"), indent=1)
    config = AutoConfig.from_pretrained(work, trust_remote_code=True)
    config._attn_implementation = "eager"  # no flash_attn on CPU
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.float64).double().eval()
    # The remote gate drops tokens over an expert capacity; the model is served (and the reference routes) without:
    sys.path.insert(0, os.path.join(HERE, "original_extra"))
    from no_capacity_drop import no_capacity_drop

    no_capacity_drop(model)
    g = torch.Generator().manual_seed(SEED)
    with torch.no_grad():  # random everywhere (init may leave zeros/ones); norm weights around 1
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=g) * 0.02
            p.copy_(noise + 1.0 if ("norm" in name and p.dim() == 1) else noise * (10 if "bias" in name else 1))
    model.save_pretrained(work, safe_serialization=True)
    saved = json.load(open(f"{work}/config.json"))
    saved.pop("auto_map", None)  # the reference loads it with its own classes
    # The remote config class writes its own model_type; the pinned Hub config.json already has the native one.
    saved["model_type"] = cfg["model_type"]
    json.dump(saved, open(f"{work}/config.json", "w"), indent=1)
    ids, padded, mask = inputs(cfg["vocab_size"])
    torch.save({"ids": ids, "padded": padded, "mask": mask, "lp": logprobs(model, ids),
                "lp_padded": logprobs(model, padded, mask)}, f"{work}/original.pt")
    print(f"original: {type(model).__name__}, {sum(p.numel() for p in model.parameters()):,} params")


def ref(work):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(work, torch_dtype=torch.float64, attn_implementation="eager",
                                                       output_loading_info=True)
    model = model.double()
    model.eval()
    print(f"reference: {type(model).__name__}; loading info: "
          + ", ".join(f"{k}={sorted(v)[:6]}" for k, v in info.items() if v))
    o = torch.load(f"{work}/original.pt")
    d = (logprobs(model, o["ids"]) - o["lp"]).abs()
    dp = (logprobs(model, o["padded"], o["mask"]) - o["lp_padded"]).abs()
    batch = d.max().item()
    padded_real = dp[1, PAD:].max().item()
    unpadded_row = dp[0].max().item()
    print(f"max |logprob diff|: batch {batch:.3g}, padded row (real positions) {padded_real:.3g}, "
          f"unpadded row of the padded batch {unpadded_row:.3g}")
    ok = max(batch, padded_real, unpadded_row) < 1e-4
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    {"orig": lambda: orig(sys.argv[2], sys.argv[3]), "ref": lambda: ref(sys.argv[2])}[sys.argv[1]]()
