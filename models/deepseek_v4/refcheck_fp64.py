"""Refcheck: DeepSeek's own inference code (CPU kernels from original_extra/) vs the reference transformers
implementation (merged PR + reference_fix.patch), same random weights, on the spec's tiny config.

  <original python> refcheck.py orig <original dir> <work dir>     # random weights (DeepSeek's names) + log-probs
  <reference python> refcheck.py ref <work dir>                    # load them via from_pretrained, compare

The original's weights go through the reference's own loading path (conversion_mapping), as the released
checkpoint does. Pass: max |logprob diff| < 1e-4 on every row (rows unpadded; the original takes no mask).
"""

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "..", "deepseek_v4.json")))
SEQ, ROWS, SEED = 300, 2, 0


def inference_config(c):
    """The tiny config (transformers format) in DeepSeek's ModelArgs format."""
    rs = c["rope_scaling"]
    return {
        "max_batch_size": 4, "max_seq_len": 1024, "dtype": "bf16", "scale_fmt": None, "expert_dtype": None,
        "vocab_size": c["vocab_size"], "dim": c["hidden_size"], "moe_inter_dim": c["moe_intermediate_size"],
        "n_layers": c["num_hidden_layers"], "n_hash_layers": c["num_hash_layers"], "n_mtp_layers": 0,
        "n_heads": c["num_attention_heads"], "n_routed_experts": c["n_routed_experts"],
        "n_shared_experts": c["n_shared_experts"], "n_activated_experts": c["num_experts_per_tok"],
        "score_func": c["scoring_func"], "route_scale": c["routed_scaling_factor"], "swiglu_limit": c["swiglu_limit"],
        "q_lora_rank": c["q_lora_rank"], "head_dim": c["head_dim"], "rope_head_dim": c["qk_rope_head_dim"],
        "norm_eps": c["rms_norm_eps"], "o_groups": c["o_groups"], "o_lora_rank": c["o_lora_rank"],
        "window_size": c["sliding_window"], "compress_ratios": c["compress_ratios"],
        "compress_rope_theta": c["compress_rope_theta"], "original_seq_len": rs["original_max_position_embeddings"],
        "rope_theta": c["rope_theta"], "rope_factor": rs["factor"], "beta_fast": rs["beta_fast"],
        "beta_slow": rs["beta_slow"], "index_n_heads": c["index_n_heads"], "index_head_dim": c["index_head_dim"],
        "index_topk": c["index_topk"], "hc_mult": c["hc_mult"], "hc_sinkhorn_iters": c["hc_sinkhorn_iters"],
        "hc_eps": c["hc_eps"],
    }


def inputs(vocab):
    g = torch.Generator().manual_seed(SEED)
    return torch.randint(2, vocab, (ROWS, SEQ), generator=g)


def orig(original_dir, work):
    sys.path.insert(0, os.path.join(original_dir, "cpu_support"))
    import run_original

    os.makedirs(work, exist_ok=True)
    cfg = inference_config(SPEC["tiny_config"])
    model = run_original.build(cfg, seed=SEED, dtype=torch.float64)
    run_original.save(model, f"{work}/model.safetensors")
    ids = inputs(cfg["vocab_size"])
    lp = torch.stack([run_original.logprobs(model, ids[i : i + 1])[0] for i in range(ROWS)])
    torch.save({"ids": ids, "logprobs": lp}, f"{work}/original.pt")
    json.dump(SPEC["tiny_config"], open(f"{work}/config.json", "w"), indent=1)
    print(f"original: {sum(p.numel() for p in model.parameters()):,} params, logprobs {tuple(lp.shape)}")


def ref(work):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(work, dtype=torch.float64).double().eval()
    out = torch.load(f"{work}/original.pt")
    with torch.no_grad():
        lp = torch.stack([model(out["ids"][i : i + 1]).logits[0].float().log_softmax(-1) for i in range(ROWS)])
    diff = (lp - out["logprobs"]).abs()
    per_row = [round(d.max().item(), 8) for d in diff]
    agree = (lp.argmax(-1) == out["logprobs"].argmax(-1)).float().mean().item()
    worst = diff.amax(-1).argmax(-1).tolist()
    print(f"max |logprob diff| per row: {per_row}; argmax agreement {agree:.4f}; worst positions {worst}")
    print("PASS" if max(per_row) < 1e-4 else "FAIL")


if __name__ == "__main__":
    orig(*sys.argv[2:4]) if sys.argv[1] == "orig" else ref(sys.argv[2])
