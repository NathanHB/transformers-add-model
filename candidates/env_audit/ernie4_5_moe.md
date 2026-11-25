# Env audit: ernie4_5_moe (ERNIE-4.5-21B-A3B, PR #39228)

Merge `b4115a42` + `models/ernie4_5_moe/reference_fix.patch` (routing weights from the unbiased softmax, as upstream
#39581; stale modeling files regenerated). Original: Hub remote code @25a64672, run with transformers 4.53.2, plus
`original_extra/batched_rope.py`.

**Result: no FIX items. The spec is unchanged.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | The merged model uses `attention_mask` only for the causal mask (modeling_ernie4_5_moe.py:549 `create_causal_mask`, then eager/sdpa). The MoE block (:322-380) ignores the mask: no capacity, no dropping. The original's dispatch has capacity `int(moe_capacity * T // E)` (orig modeling:595-619). With `moe_capacity` equal to the number of experts, that is T slots per expert, and T is the batch × seq count including pads. A token can't take two slots in one expert, so nothing is ever dropped, and pads change nothing. The `about` says so. The tiny config keeps `moe_capacity` = [8,8,8] = `moe_num_experts`. Refgrade padded row1: 1.79e-6. |
| A2 checkpoint layout | ok | The PR has no conversion script and no conversion mapping. Refgrade against the remote code: `renamed 0`, `reference_unused []`, `unfilled []`. So the merged names equal the original's (q/k/v/o_proj, mlp.gate/experts.N.{gate,up,down}_proj, shared_experts, moe_statics.e_score_correction_bias). RoPE is interleaved on both sides (merged :150-155 `repeat_interleave` + pairwise rotate_half; orig :100-107 `stack([sin,sin]).reshape`). There is no q/k row permutation. The `about` makes no layout claim. The checkpoint's `mtp_*` weights are unused by the merged model, and `impl_total` covers them. |
| A3 config fields | ok | `moe_capacity`: the merged model ignores it, and with the released values that is behaviour-identical (see A1, stated in `about`). `num_nextn_predict_layers` / `multi_token_pred_lambda` (MTP): the merged model has no MTP. The original builds `mtp_block` only `if ... self.training` (orig :1065), so inference is identical. Fidelity accepts either `param_total` (with MTP) or `impl_total` (fidelity_check.py:53). `moe_layer_end_index` is absent from the release: -1 means the last layer on both sides (merged config :239, orig config :175). `moe_use_aux_free` true means the correction bias is used for selection only, after the fix (merged :343-345). `use_cache: false` doesn't matter, because the grader passes use_cache explicitly. |
| A4 call semantics | ok | Plain causal LM. The remote `apply_rotary_pos_emb` breaks for batched position_ids. The `about` explains this, and `batched_rope.py` handles it. |
| B5 derived equalities | ok | hidden = heads × head_dim: 2560 = 20×128, and 64 = 4×16 ✓ (head_dim is derived on both sides: merged :204, orig :207). heads % kv_heads: 20/4, 4/2 ✓. top-k < experts: 6/64, 2/8 ✓. `moe_capacity` = experts: [64]×3 vs 64, and [8]×3 vs 8 ✓ (all three entries equal, so the T<E branch is irrelevant). Shared experts 2 = 2 ✓. `moe_layer_start_index` 1 = 1 ✓ (layer 0 dense). interval 1 = 1 ✓. MoE layers run to the last layer: release end -1 means 27, and the tiny config has end 2 = num_layers-1 ✓. `tie_word_embeddings` true ✓. `use_bias` false ✓. |
| B6 layer types | ok | Layer 0 is a dense MLP, and layers 1-2 are MoE with 2 shared experts, the gate and a randomized `e_score_correction_bias`. So selection (biased) differs from the weights (unbiased), and the #39581 fix is exercised. MTP: n.a. (the merged model has none). |
| C7 optional deps | ok | torch 2.7.1 (Dockerfile:19), with a best-effort matching torchaudio. This is not the torch 2.15 OSError case (recorded, already checked). |
| C8 original runs | ok | Refgrade with the remote code passes once the shipped helper is applied. I ran the grader's `check --impl remote:` with `batched_rope(model)` applied after `grade.build`: ok=True, logprobs 1.73e-6, padded 1.82e-6/1.79e-6, generation equal with and without the cache. Unpatched, batched `generate` crashes, as the `about` says. |
| D9 weight matching | ok | Identical layout (renamed 0). Remote-original regrade: ok=True (above). An agent that adds MTP modules gets them `unfilled`, unused in forward. |
| D10 verifier time | ok | regression is []. Local `build.py validate`: whole verifier about 47 s to equivalence and about 70 s with review (oracle and no-op). Refgrade (ref + check) took 14 s. Well under the budgets. |
| D11 tolerance margin | ok (6.7×) | The reference's own fp32-vs-fp64 gap is 1.49e-5 (full) and 1.49e-5 (padded real), measured with fp64tools strict float64 on the grader's weights and inputs (scratch `refgap.py`). The margin vs 1e-4 is 6.7×. MoE routing with float32 softmax is the noise source. It is the largest gap of my four envs, but it is above the 3× threshold. |

## Fixes

None. Validate (previous, unchanged spec): no-op 0, oracle 1.
