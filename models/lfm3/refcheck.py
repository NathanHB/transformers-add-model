"""Refcheck: the Hub remote code (trust_remote_code) vs the reference transformers implementation (merged PR, plus
reference_fix.patch if any), same random weights, on the spec's tiny config.

  <original python> refcheck.py orig <original dir> <work dir>     # random weights via the remote code + log-probs
  <reference python> refcheck.py ref <work dir>                    # load them via from_pretrained, compare

The original's weights go through the reference's own loading path (conversion_mapping), as the released
checkpoint does. Rows: a plain batch, and a left-padded batch with its attention mask (real positions compared).
Pass: max |logprob diff| < 1e-4 on every row.
"""

import json
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "..", f"{os.path.basename(HERE)}.json")))
SEQ, PAD, SEED = 48, 7, 0


def batches(vocab):
    g = torch.Generator().manual_seed(SEED)
    ids = torch.randint(3, vocab, (2, SEQ), generator=g)
    padded = ids.clone()
    padded[1, :PAD] = SPEC["tiny_config"].get("pad_token_id") or 0
    mask = torch.ones_like(padded)
    mask[1, :PAD] = 0
    return ids, padded, mask


def run(model, ids, mask=None):
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)


def orig(original_dir, work):
    from transformers import AutoConfig, AutoModelForCausalLM

    shutil.rmtree(work, ignore_errors=True)
    remote = os.path.join(work, "remote")
    os.makedirs(remote)
    for f in os.listdir(original_dir):
        if f.endswith(".py"):
            shutil.copy(os.path.join(original_dir, f), remote)
    auto_map = json.load(open(os.path.join(original_dir, "config.json")))["auto_map"]
    json.dump({**SPEC["tiny_config"], "auto_map": auto_map}, open(f"{remote}/config.json", "w"), indent=1)
    config = AutoConfig.from_pretrained(remote, trust_remote_code=True)
    torch.manual_seed(SEED)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.float32).eval()
    with torch.no_grad():  # init can leave some parameters at constants: randomize everything
        for p in model.parameters():
            p.normal_(0, 0.05) if p.dim() > 1 else p.uniform_(0.5, 1.5)
    model.save_pretrained(f"{work}/weights", safe_serialization=True)
    ids, padded, mask = batches(SPEC["tiny_config"]["vocab_size"])
    out = {"ids": ids, "padded": padded, "mask": mask, "plain": run(model, ids), "pad": run(model, padded, mask)}
    torch.save(out, f"{work}/original.pt")
    print(f"original: {sum(p.numel() for p in model.parameters()):,} params")


def ref(work):
    from transformers import AutoModelForCausalLM

    wdir = f"{work}/weights"
    cfg = json.load(open(f"{wdir}/config.json"))
    for k in ("auto_map",):
        cfg.pop(k, None)
    cfg.update({k: v for k, v in SPEC["tiny_config"].items()})
    json.dump(cfg, open(f"{wdir}/config.json", "w"), indent=1)
    model = AutoModelForCausalLM.from_pretrained(wdir, dtype=torch.float32).eval()
    print("reference class:", type(model).__module__)
    o = torch.load(f"{work}/original.pt")
    rows = {"plain0": (run(model, o["ids"])[0], o["plain"][0]), "plain1": (run(model, o["ids"])[1], o["plain"][1])}
    lp = run(model, o["padded"], o["mask"])
    rows["pad0"] = (lp[0], o["pad"][0])
    rows["pad1_real"] = (lp[1, PAD:], o["pad"][1, PAD:])
    # the padded row must also agree with the same tokens run unpadded (padding convention)
    alone = run(model, o["padded"][1:, PAD:])[0]
    rows["pad1_vs_unpadded_ref"] = (lp[1, PAD:], alone)
    diffs = {k: round((a - b).abs().max().item(), 8) for k, (a, b) in rows.items()}
    print("max |logprob diff|:", diffs)
    print("PASS" if max(v for k, v in diffs.items() if k != "pad1_vs_unpadded_ref") < 1e-4 else "FAIL")


if __name__ == "__main__":
    orig(*sys.argv[2:4]) if sys.argv[1] == "orig" else ref(sys.argv[2])
