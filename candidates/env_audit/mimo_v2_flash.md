# Env audit: mimo_v2_flash (MiMo-V2-Flash, PR #45144)

Merge `9f909e0f` (no reference_fix). Merged modeling: `modeling_mimo_v2_flash.py` (below `mod:`). Modular:
`modular_mimo_v2_flash.py` (`modular:`). Original: Hub remote code @a1a537e9
(`tasks/mimo_v2_flash/environment/original/MiMo-V2-Flash/modeling_mimo_v2_flash.py`, `orig:`), plus the CPU shim
`cpu_support/run_original.py`. The spec has no `about` text.

**Result: one FIX, D9/fidelity: `impl_total` excludes the routing-bias buffers, so an original-faithful port fails
fidelity.** This is the most likely cause of the full28 pi failure ("308.78B vs 309.79B"). MTP is not the cause.

## The fidelity false failure

- The merged router makes `e_score_correction_bias` a persistent **buffer** (mod:157, DeepseekV3TopkRouter). The
  original makes it an `nn.Parameter` (orig:187).
- Spec `checkpoint.impl_total` = 308,778,768,832 = the merged model's **parameters only**. The oracle's fidelity.log:
  `308,778,768,832 parameters (+12,032 in buffers); impl_total 308,778,768,832, param_total 309,785,318,400 -> match`.
- I counted the original's model on meta with the released config (mimo_v2_flash-orig venv):
  **308,778,780,864 params, 0 buffers** = merged params + 12,032 (47 MoE layers × 256 experts). It matches neither
  `impl_total` nor `param_total`, so `fidelity_check.py` prints "MISMATCH". An agent that keeps the bias as a Parameter
  (the original's choice, and a reasonable one) fails fidelity even with a perfect model. Read quickly, that log line
  says "308.78B vs 309.79B". This is the trap ENV_BUILDING.md already describes ("set `impl_total` = parameters +
  buffers", deepseek_v3/sarvam_mla).
- MTP (the question asked): it is **not** required, and an agent can't be expected to add it. The original remote
  code builds no MTP module (no `mtp` anywhere in orig). The merged model drops the checkpoint's `model.mtp.*` weights
  (`_keys_to_ignore_on_load_unexpected = [r"^model\.mtp\."]`, modular:316 / mod:490). Only the safetensors index lists
  `model.mtp.layers.N.*`. param_total − 308,778,780,864 = 1,006,537,536 is exactly those MTP weights. `impl_total` exists
  for this case, so an agent without MTP passes once `impl_total` counts the bias.

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | Only `create_causal_mask` / `create_sliding_window_causal_mask` (mod:560-574). The sinks are a per-head logit concatenated after the mask (mod:330-340), as in orig:108-120. MoE routing ignores the mask. The original builds the same two masks (orig `MiMoV2Model.forward`). |
| A2 checkpoint layout | ok | The PR ships `convert_mimo_v2_flash_weights_to_hf.py`, but it only rewrites **config.json** ("Safetensors and the tokenizer are reused as-is"). Weights load through `conversion_mapping` (qwen2_moe per-expert → fused `gate_up_proj`, plus `attention_sink_bias` → `sinks`). The release is FP8 block-quantized (`weight_scale_inv`, `quantization_config`); `from_pretrained` dequantizes it. RoPE is rotate_half on the first `int(head_dim×0.334)` dims in both (orig:375-383 split rope/nope; mod uses glm4_moe's partial `apply_rotary_pos_emb`). No permutation. The prompt makes no format claim. |
| A3 config fields | ok (note) | The merged config ignores most Hub fields and hard-codes their released values: `hybrid_layer_pattern` (default formula `i==0 or (i+1)%6==0`), `moe_layer_freq` (dense first), `rope_theta`/`swa_rope_theta`/`partial_rotary_factor` (fixed `rope_parameters` defaults, modular:118-122, `convert_rope_params_to_dict` returns kwargs), `layernorm_epsilon` (uses `rms_norm_eps` default 1e-5), `swa_num_key_value_heads` (= 2×kv, mod:359), `swa_head_dim`/`swa_v_head_dim`, `add_*_sink_bias` (sinks on SWA only), `sliding_window_size`/`attention_chunk_size`. Every released value equals the hard-coded one, so honouring the fields gives the same model, and no false failure comes from this. |
| A4 call semantics | ok | Plain causal LM. |
| B5 derived equalities | ok | swa_kv = 2×kv: 8 = 2×4, 4 = 2×2 ✓. swa heads = heads, swa_head_dim = head_dim, swa_v = v ✓. rotary = int(head_dim×0.334) even: 64, 8 ✓. head_dim ≠ v_head_dim (192/128, 24/16, both 1.5) ✓. hidden ≠ heads×head_dim in both ✓. sliding_window = sliding_window_size = attention_chunk_size (128; 32) ✓, and 32 < SEQ 300 and < prompt+gen 60 ✓. Pattern [0,1,1,1,1,0] = merged default for 6 layers ✓. moe_layer_freq [0,1,...] = merged default ✓. Thetas 5e6/1e4 and eps 1e-5 equal the merged hard-codes ✓ (they must stay so: the merged code ignores them). routed_scaling_factor null → 1.0 ✓. |
| B6 layer types | ok | Full attention (no sinks), SWA with sinks and doubled kv heads, a dense first layer and MoE layers are all present. MTP: n.a. (neither side builds it). |
| C7 optional deps | ok | torch 2.12.1, not the 2.15 case. regression is []. |
| C8 original runs | ok | The prompt points to `cpu_support/run_original.py` (it works around the eager `position_ids` bug and the SDPA sink drop). The image ships it under `/app/original/cpu_support`. The refcheck through the grader worked (D11). |
| D9 weight matching / fidelity | **FIX** | Names and fusions match: the earlier refcheck through the grader passed with per-expert weights and `attention_sink_bias`. Fidelity rejects the original's Parameter bias (see above). |
| D10 verifier time | ok | Oracle verify took 47 s in total locally (equivalence 5 s). regression is []. |
| D11 tolerance margin | ok | Refcheck orig-vs-ref (`.cache/work/mimo_v2_flash-refcheck/check.log`): 2.0e-6 full, 1.5e-6 padded, generation equal. The reference's own fp32-vs-fp64 gap is 8.6e-6 full and 5.2e-6 padded, an **11x** margin. |

## Proposed fixes

1. `models/mimo_v2_flash.json`, `checkpoint`:
   ```diff
   -  "impl_total": 308778768832
   +  "impl_total": 308778780864
   ```
   That is the merged model's parameters plus persistent buffers (308,778,768,832 + 12,032). It equals the original's
   parameter count. The oracle still matches (params+buffers), an agent with a buffer bias matches (params+buffers),
   and an agent with a Parameter bias matches (params). Rebuild the task (`tests/env.json` carries it) and re-grade
   the full28 pi trial's fidelity: if its log reads `308,778,780,864 parameters`, the fix flips it.
2. Optional `about` (one sentence, removes the MTP doubt): "The checkpoint's safetensors also hold `model.mtp.*`
   (multi-token-prediction) weights that the remote code never builds; leave them out: the graded parameter count is
   the model without them."

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code via run_original.patch_eager, transformers 4.57.6: all 4 modes ok; cached step 1.9e-6; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
