# Env audit: minimax_m2 (MiniMax-M2.5, PR #42028)

Merge `7a2bf25f` (no reference_fix). Merged: `modular_minimax_m2.py` (`modular:`). Original: Hub remote code @2515a3ea
(`tasks/minimax_m2/environment/original/MiniMax-M2.5/`, `orig:` = modeling_minimax_m2.py, `origcfg:` = configuration).
The spec has no `about` text.

**Result: no FIX items.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | One `create_causal_mask` (modular:328-335). MoE routing ignores the mask; the original uses the mask only in the training-time aux loss (orig:542-575). The original uses `create_causal_mask` because `sliding_window` is None (orig:465). |
| A2 checkpoint layout | ok | No conversion script. `conversion_mapping`: mixtral's (`block_sparse_moe` → `mlp`, per-expert `w1/w3` → fused `gate_up_proj`, `w2` → `down_proj`) plus `block_sparse_moe.e_score_correction_bias` → `mlp.e_score_correction_bias`. The release is FP8 (`weight_scale_inv`). RoPE is rotate_half on the first `rotary_dim` dims in both (orig:222-228; glm4_moe `apply_rotary_pos_emb` via partial_rotary_factor = rotary_dim/head_dim, modular:217-219). q_norm/k_norm span the whole projection (heads×head_dim) in both (orig:255-256; FlexOlmoAttention). No permutation. Meta counts: original 228,689,748,992 params + 15,872 buffers = `param_total` = merged. |
| A3 config fields | ok (note) | The merged code ignores `use_qk_norm` (always on), `qk_norm_type` (always per_layer), `attn_type_list` (always full), `use_mtp`/`num_mtp_modules`/`mtp_transformer_layers`, `scoring_func` (always sigmoid), `use_routing_bias` (always), and `shared_intermediate_size` (no shared expert). Every released value equals the hard-coded behaviour. The original doesn't build MTP either, and the checkpoint ships no MTP weights. `rotary_dim` becomes partial_rotary_factor 0.5 on both sides. |
| A4 call semantics | ok | Plain causal LM. |
| B5 derived equalities | ok | rotary_dim/head_dim = 0.5 (64/128; 8/16) ✓. GQA 48/8, 4/2 ✓. top-k < experts (8/256; 2/8) ✓. Theta 5e6 ✓. Weak spot, not a false failure: hidden ≠ heads×head_dim in the release (3072 vs 6144) but equal in the tiny config (64 = 4×16). An agent that conflates them passes equivalence, but fidelity catches it. |
| B6 layer types | ok | One layer type (full attention + sigmoid-routed MoE with correction bias) in both. No MTP or shared expert on either side. |
| C7 optional deps | ok | torch 2.9.1, not the 2.15 case. regression is []. |
| C8 original runs | ok | transformers 4.57.1 in the image. I ran grader `check --impl remote:` locally with 4.57.6 (solar_open-orig venv) and got bitwise equality. |
| D9 weight matching | ok | Per-expert w1/w2/w3 and `block_sparse_moe` names match through the grader's expert fusing. Refgrade: reference_unused [], unfilled []. The gmm Kimi trials scored 18/18. |
| D10 verifier time | ok | Oracle verify took 47 s in total locally (equivalence 5 s). |
| D11 tolerance margin | ok | Refgrade orig-vs-ref: 0.0 full, 0.0 padded, generation equal. The reference's own fp32-vs-fp64 gap is 4.1e-6 full and 3.9e-6 padded, a **24x** margin. |

## Proposed fixes

None.

Optional (strengthens the check, not a false-failure fix): set the tiny `num_attention_heads × head_dim != hidden_size`,
as in the release (e.g. `head_dim: 24, rotary_dim: 12`). That would need a re-validate.

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code, transformers 4.57.1: all 4 modes ok; cached step 1.7e-6; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
