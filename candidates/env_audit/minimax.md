# Env audit: minimax (MiniMax-Text-01, PR #35831)

Merge `55736eea` + `models/minimax/reference_fix.patch`. The fix makes `apply_rotary_pos_emb` rotate only the first
`cos.shape[-1]` = `head_dim × partial_rotary_factor` dims, and makes the decay buffers non-persistent (the grader
randomized them, which gave NaN). Original: Hub remote code @c07865bf, run with transformers 4.45.2 + einops, plus the
CPU flash-attn shim `original_extra/cpu_support/flash_attn_cpu.py`. The env's `config` is the converted `-hf` config.

**Result: one clarification to `about` (A2). The model, tiny config and reference are unchanged.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | The softmax layers mask padding through the causal mask (masking_utils). The lightning (linear) layers zero the padded positions' **values** before the block recurrence, in prefill only (modular_minimax.py:313-316). The decoder passes them the 2D mask only on the first step (:571-574). That is equivalent to the shared rule (zero padded states): `qkv_proj` has no bias, so a pad contributes 0 to both the intra-block product and the KV state. Positions still count in the decay on both sides. The released original masks V the same way in lightning layers (orig :280-281), but its FA2 softmax layers drop the mask (`attn_mask` vs `attention_mask`). The shim restores masking by default (`MASK_PADDING_IN_SOFTMAX_ATTENTION = True`), and the `about` tells the agent to read the shim's docstring. Refgrade padded: 1.97e-6 / 1.55e-6. |
| A2 checkpoint layout | fix (done) | The PR has no converter. The `-hf` checkpoint's `model.safetensors.index.json` (fetched) has exactly the remote index's names: `self_attn.{qkv_proj,out_proj,output_gate,norm}` (linear layers), `self_attn.{q,k,v,o}_proj` (softmax layers), `block_sparse_moe.{gate,experts.N.w1/w2/w3}`. Only the config was converted. RoPE is rotate-half on both sides (orig :397-401). There is no permutation. The `about` said only "the transformers-format config the released checkpoint was converted to", which could read as the weights being converted too. Added: only the config was converted, and the weights keep the remote code's names and layout. |
| A3 config fields | ok | The `-hf` config has `rotary_dim: 64` (and `head_dim` 128 ≠ hidden/heads 96) but no `partial_rotary_factor`. The fixed reference sizes RoPE from the default init's `partial_rotary_factor`. The tiny config sets both consistently (rotary_dim 12 = 24 × 0.5). So an agent that honors `rotary_dim` (the obvious reading, and the original's: orig :482) and one that uses `partial_rotary_factor` both grade correctly. `layer_types` (merged) and `attn_type_list` (remote) are both in the tiny config and agree. `*_alpha_factor` / `*_beta_factor` (-hf names) and `layernorm_*_alpha/beta` (remote names) are both present with equal values. |
| A4 call semantics | ok | Plain causal LM. `generate` uses the lightning-state cache. Refgrade: generation equal with and without the cache, and reference cache-consistent True. |
| B5 derived equalities | ok | `rotary_dim` = `head_dim` × 0.5: 64 = 128×0.5, and 12 = 24×0.5 ✓. `head_dim` ≠ hidden/heads: 128 vs 96, and 24 vs 16 ✓ (the inequality is kept, so an agent deriving head_dim fails rightly). heads/kv: 64/8, 4/2 ✓. top-k < experts: 2/32, 2/4 ✓. Layer pattern: the release is 7 linear + 1 full, repeated, last layer full. The tiny config is [linear, linear, full] with the last layer full ✓ (both types present, the same in `attn_type_list`). `block_size` 256 = 256, with the 300-token grade input spanning 2 blocks ✓ (inter-block decay exercised). `shared_intermediate_size` 0 = 0 ✓. `postnorm` true ✓. The alpha factors equal the release's 3.5566 (= (2×80)^0.25, stored, not derived) ✓. `sliding_window` null ✓. `tie_word_embeddings` false ✓. |
| B6 layer types | ok | Linear (lightning) and full (softmax GQA, partial RoPE) layers, a sparse MoE on every layer, 2 lightning blocks in prefill, and the decode path in `generate`. The release has no shared experts (`shared_intermediate_size` 0). |
| C7 optional deps | ok | torch 2.7.0. This is not the torch 2.15 OSError case (recorded, already checked). |
| C8 original runs | ok | `.cache/envkit/minimax-refgrade.sh` (shim `install()` then grader `check --impl remote:`): ok=True. |
| D9 weight matching | ok | Identical layout to the original. The remote-original regrade has `renamed []`, `reference_unused []`, `unfilled []`. The decay buffers are non-persistent in the reference, so an agent that keeps them persistent gets them `unfilled`, and they keep their computed values. |
| D10 verifier time | ok | regression is []. Previous local validate: equivalence about 72 s cumulative (oracle) and 100 s (no-op). The whole verifier is about 1.5-2 min. Refgrade took 12 s. |
| D11 tolerance margin | ok (52×) | The reference's own fp32-vs-fp64 gap is 1.93e-6 (full) and 1.93e-6 (padded real), with strict float64 on the grader's weights and inputs. The margin vs 1e-4 is 52×. |

## Fixes

- `models/minimax.json` `original.about`: "Only the config was converted: the checkpoint's weights keep the remote
  code's names and layout (`model.safetensors.index.json`)". This is `about` only, rebuilt with `python3 build.py minimax`.
