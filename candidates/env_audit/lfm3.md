# Env audit: lfm3 (LFM3-1.7B, PR #50322)

Merge `7d6cae08`, plus `models/lfm3/reference_fix.patch` (a `rope_type: default` with `partial_rotary_factor < 1`
becomes `proportional`). Merged modeling: `src/transformers/models/lfm3/modeling_lfm3.py` (below `mod:`). Modular:
`modular_lfm3.py`. Original: Hub remote code @0dc4268b (`tasks/lfm3/environment/original/LFM3-1.7B/`, below `orig:`).
The spec has no `about` text.

**Result: one FIX, C7 (already known): rebuild the image with 9eed759.** Everything else is ok.

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | Attention layers use the masks from `create_causal_mask` / `create_sliding_window_causal_mask` (mod:544-556). Conv layers get `create_recurrent_attention_mask` (mod:555). That is a 2D mask, or None when the mask is all ones or on a 1-token decode (masking_utils:1454-1484). Lfm2ShortConv applies `apply_mask_to_padding_states` before `in_proj` (mod:376). This is exactly the shared rule. The original does the same (orig:370) and then **re-masks after `in_proj`** (orig:374-376, "with `conv_bias` the projection makes the padded positions non-zero again"). The merged code doesn't re-mask. The two are identical while `conv_bias` is false, which holds in both the release and the tiny config. No MoE, pooling or compressed KV. |
| A2 checkpoint layout | ok | The PR ships no conversion script. `conversion_mapping.py` gets one rename, `self_attn.gate_proj` → `self_attn.g_proj`, so the released weights keep the remote code's names and load as-is. RoPE is rotate_half in fp32 in both (orig:204-210; mod uses olmo's `apply_rotary_pos_emb`). There is no q/k permutation and no fused or reshaped tensors. Shapes are identical: the original's meta param count is 1,728,801,536, equal to `param_total`. The prompt makes no "own format" claim. |
| A3 config fields | ok | Released `rope_parameters.full_attention = {rope_type: default, partial_rotary_factor: 0.5}`. The original treats this as zero-tail partial RoPE: frequencies follow the full head_dim and the tail is zeroed (orig:72-110, documented in its docstring). The merged code needs the reference_fix to do the same. An agent porting the original matches. `use_attention_gate` is absent from the config and defaults to True, matching the original (always gated). `conv_bias` false is honoured. |
| A4 call semantics | ok | Plain causal LM. The original's packed-document logic only triggers with explicit `position_ids`, which the grader never passes. Its `_prefill` and generate overrides give the same tokens: refgrade shows generation equal with and without the cache. |
| B5 derived equalities | ok | hidden = heads×head_dim: 2048 = 16×128, 64 = 4×16 ✓. GQA: 16/4, 4/2 ✓. Rotated dims = head_dim×0.5: 64 and 8 ✓ (zero tail 64 and 8). Layer pattern `i%4==2` → full, `i%4==0 & i>0` → sliding, else conv: the tiny `[conv,conv,full,conv,sliding,conv]` is the release's first 6 layers. The first and last layers are conv in both ✓. sliding_window < SEQ (300) and < prompt+gen (60): 16 ✓ (release 256 < 262k). conv_L_cache 7 (width-7 conv, torch path) ✓. tie_word_embeddings and use_sandwich_norm true in both ✓. |
| B6 layer types | ok | conv, full_attention and sliding_attention (with its own RoPE theta) are all present. The gate and the sandwich norms are on. |
| C7 optional deps | **FIX (known)** | The image has torch 2.15.0 (Dockerfile:19,29) and an unloadable torchaudio. Regression covers `tests/models/lfm2`, `tests/models/lfm2_moe`. Rebuild with 9eed759 (`task/Dockerfile` removes torchaudio when it can't load). |
| C8 original runs | ok | transformers 5.21.0 in `/opt/original/venv`. On CPU the conv takes the torch path (`use_wide_kernel` false, width 7 > 4). I ran the grader `check --impl remote:` locally with the lfm3-orig venv and it worked (D11). |
| D9 weight matching | ok | The original's names (`self_attn.gate_proj` [heads, hidden], `feed_forward.w1/w2/w3`, `conv.in_proj/conv/out_proj`) match through the grader. Refgrade: reference_unused [], unfilled [], bitwise. |
| D10 verifier time | ok | Oracle verify took 74 s in total locally (regression 9 s, equivalence 5 s). This is far under the budgets. |
| D11 tolerance margin | ok | Refgrade (grader, ref = oracle tree, orig = remote code): logprobs 0.0, padded 0.0, generation equal both ways. The reference's own fp32-vs-fp64 gap is 1.30e-5 on the full batch and 9.0e-6 on the padded row's real positions, a **7.7x** margin. |

## Proposed fixes

- C7: rebuild/republish the lfm3 image after 9eed759 (`infra/images.py create lfm3`, wait for `RUNNING`).

Notes (no change needed):
- The original re-masks after `in_proj` and the merged code doesn't. That matters only with `conv_bias: true`, which
  no config uses. If a future tiny config turns `conv_bias` on, the reference and the original diverge on padded rows.
- The shared prompt text says weights are "hundreds of GB" (the 1.7B checkpoint is about 3.4 GB). This is cosmetic.
- fp64 measurement artifact: running the reference in float64 with the left-padding mask gives NaN on the padded
  row (fully-masked pad queries, then NaN × 0 through conv/attention). The grader runs in fp32 and isn't affected.
  The padded margin above was measured on the unpadded equivalent (row 1 without pads, position_ids 37..299).

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code, transformers 5.21.0: all 4 modes ok; cached step 3.3e-6; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
