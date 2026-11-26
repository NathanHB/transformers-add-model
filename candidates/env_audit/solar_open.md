# Env audit: solar_open (Solar-Open-100B, PR #43244)

Merge `93dd4fb9` (no reference_fix). Merged: `modular_solar_open.py` (`modular:`), Glm4Moe-based. Original: Hub remote
code @4ad167d3 (`tasks/solar_open/environment/original/Solar-Open-100B/`, `orig:` = modeling_solar_open.py, `origcfg:` =
configuration). The spec has no `about` text.

**Result: no FIX items.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | Glm4MoeModel: one `create_causal_mask`, applied to scores. MoE routing ignores the mask. The original is the same (orig:64-74, 489-530). |
| A2 checkpoint layout | ok | No conversion script. `conversion_mapping`: qwen2_moe's (per-expert `gate/up/down_proj` → fused). The release is bf16, with names `mlp.experts.N.*`, `mlp.shared_experts.*`, `mlp.gate.{weight,e_score_correction_bias}`, which equal the merged names after fusing. RoPE is rotate_half (Llama-style block rotation; orig:19 header, 85, 121) in both, with partial factor 1.0. No permutation. Meta counts: original 102,651,799,552 params (bias as Parameter) = `param_total` = merged 102,651,793,408 + 6,144 buffers. Both pass fidelity. |
| A3 config fields | ok | The merged code deletes `intermediate_size`, `first_k_dense_replace` and `use_qk_norm` (modular:182-184). The release has `first_k_dense_replace: 0` (no dense layer, so `intermediate_size: 10240` is dead) and no `use_qk_norm` (original default False, origcfg:133). Consistent. `rope_scaling {type: yarn, factor 2, original_max 65536}` is honoured on both sides. |
| A4 call semantics | ok | Plain causal LM. |
| B5 derived equalities | ok | yarn factor = max_pos/original_max (131072/65536 = 2; same values in the tiny config) ✓. partial_rotary_factor 1.0 ✓. GQA 64/8, 4/2 ✓. top-k < experts (8/128; 2/8) ✓. n_shared 1 ✓. n_group = topk_group = 1 ✓. first_k_dense_replace 0 ✓. pad = eos = 2 ✓. Weak spots, not false failures: hidden ≠ heads×head_dim in the release (4096 vs 8192) but equal in the tiny config (64 = 4×16); `routed_scaling_factor` 1.0 is a no-op in both. |
| B6 layer types | ok | All layers are MoE + shared expert, as in the release (no dense layer). |
| C7 optional deps | ok | torch 2.10.0, not the 2.15 case. regression is []. |
| C8 original runs | ok | transformers 4.57.6. The refcheck through the grader worked (`.cache/work/solar_open-refcheck/report.json`). |
| D9 weight matching | ok | The original's per-expert names and Parameter bias match. Refcheck: reference_unused [], unfilled [], bitwise. |
| D10 verifier time | ok | Oracle verify took 50 s in total locally (equivalence 5 s). |
| D11 tolerance margin | ok | Refcheck orig-vs-ref: 0.0 full, 0.0 padded, generation equal. The reference's own fp32-vs-fp64 gap is 6.9e-6 full and 7.4e-6 padded, a **13x** margin. |

## Proposed fixes

None.

Optional (strengthens the check, not a false-failure fix): make the tiny `num_attention_heads × head_dim != hidden_size`
as in the release (e.g. `head_dim: 24`). This needs a re-validate. (`routed_scaling_factor` is 1.0 in the release
too, so leave it.)

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code, transformers 4.57.6: all 4 modes ok; cached step 3.6e-6; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
