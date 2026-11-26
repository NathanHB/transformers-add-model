# Env audit: minicpm3 (MiniCPM3-4B, PR #41116)

Merge `8964b4b8` (no reference_fix). Merged modeling: `modeling_minicpm3.py` (`mod:`). Modular: `modular_minicpm3.py`
(`modular:`). Original: Hub remote code @d6b14dda (`tasks/minicpm3/environment/original/MiniCPM3-4B/`,
`orig:` = modeling_minicpm.py, `origcfg:` = configuration_minicpm.py). The spec has no `about` text.

**Result: no FIX items.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | LlamaModel path: `create_causal_mask` only. MLA attention has no compressed-KV masking subtleties (full `kv_b_proj` expansion, mask applied to scores, modular:205-218). The original uses `_prepare_4d_causal_attention_mask` and adds it to scores (orig:499-505). No conv, MoE or pooling. |
| A2 checkpoint layout | ok | No conversion script or conversion_mapping entry. Weight names are identical (`q_a_proj`, `q_a_layernorm`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_a_layernorm`, `kv_b_proj`, `o_proj`, `mlp.{gate,up,down}_proj`; orig:290-380, mod:262-282). RoPE is rotate_half (non-interleaved) in both: orig:275-281 upcasts to fp32 with `rotate_half`, and the merged code uses llama's `apply_rotary_pos_emb` (modular:191-193 states the difference from DeepSeek-V2's interleaved RoPE). No permutation. The meta param count of the original is 4,073,875,968, equal to `param_total`. |
| A3 config fields | ok | `rope_scaling {type: longrope, original_max_position_embeddings: 32768}` has no `factor`. Both derive scaling 1 from max_pos/orig_max = 1 (orig:220 `sqrt(1+log(f)/log(orig))`; transformers longrope). `scale_emb`, `dim_model_base`, `scale_depth` are honoured identically (orig:941/948/1163/1337 vs modular:233, 256-261, 278, 327). `v_head_dim` absent: see B5. |
| A4 call semantics | ok | Plain causal LM. |
| B5 derived equalities | ok | **v_head_dim default**: the original uses `qk_nope_head_dim` (origcfg:161-162) and the merged code uses `hidden // heads` (modular:125-126). These agree only because qk_nope = hidden/heads: 64 = 2560/40 in the release, 16 = 64/4 in the tiny config ✓. That relation must stay. kv heads = heads (40/40, 4/4) ✓. `len(long_factor) = len(short_factor) = qk_rope/2` (16; 4) ✓. max_pos = original_max (32768) ✓, so the longrope factor is 1 in both. `head_dim` derived = qk_rope ✓. Logit scale hidden/dim_model_base: 10 in the release, 0.25 in the tiny config (non-trivial) ✓. `scale_depth/sqrt(L)` with L=2 is non-trivial ✓. Tied embeddings by default on both sides ✓. q/kv_a_layernorm eps 1e-6 by default on both sides (orig:113, mod:62) ✓. |
| B6 layer types | ok | One homogeneous MLA + dense-MLP layer, with q_lora on as in the release. |
| C7 optional deps | ok | torch 2.12.1, not the 2.15 case. regression is []. |
| C8 original runs | ok | transformers 4.49.0 with eager attention. Refgrade through the grader worked (D11). |
| D9 weight matching | ok | Same names and layout. Refgrade: reference_unused [], unfilled []. |
| D10 verifier time | ok | Oracle verify took 46 s in total locally (equivalence 4 s). |
| D11 tolerance margin | ok (narrowest of the 5) | Refgrade orig-vs-ref (grader, remote code in the minicpm3-orig venv): 1.34e-5 full and 1.33e-5 padded, generation equal. The reference's own fp32-vs-fp64 gap is 1.72e-5 full and 1.33e-5 padded, a **5.8x** margin, which is above the 3x flag. Earlier fp64 refchecks (`models/minicpm3/refcheck_fp64.py`) showed the orig-vs-ref residue is float noise. |

## Proposed fixes

None.

Notes:
- Keep `qk_nope_head_dim == hidden_size / num_attention_heads` in any future tiny config. Otherwise the reference
  (v_head_dim = hidden/heads) and the original (v_head_dim = qk_nope) silently disagree.
- The shared prompt text says "hundreds of GB" of weights (about 8 GB here). This is cosmetic.

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code, transformers 4.49.0: all 4 modes ok; cached step 3.8e-6; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
