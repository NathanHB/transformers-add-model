# Env audit: hyperclovax (HyperCLOVAX-SEED-Think-14B, PR #44956)

Merge `0f90c8e3` (no reference_fix). Merged modular: `src/transformers/models/hyperclovax/modular_hyperclovax.py`
(Granite subclass, plus post_norm1/2 and logits multiplied). Original: Hub remote code @ddcb423
(`.cache/original/HyperCLOVAX-SEED-Think-14B@ddcb423f12db/modeling_hyperclovax.py`). The spec has no `about` text.
None is needed: the merged code and the original compute the same thing (see D11).

**Result: no FIX items.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | The merged model uses `attention_mask` only through `create_causal_mask` (modeling_hyperclovax.py:422). There are no conv, recurrent, MoE or pooling layers. The original uses the standard `_update_causal_mask` (orig modeling:461, 509-620). Both use unshifted default position_ids. This matches the shared rule exactly. |
| A2 checkpoint layout | ok | The PR ships no conversion script and no conversion mapping. The pinned checkpoint's `model.safetensors.index.json` names (`model.layers.N.{input_layernorm,post_attention_layernorm,post_norm1,post_norm2,self_attn.{q,k,v,o}_proj,mlp.{gate,up,down}_proj}`, `model.embed_tokens`, `model.norm`, `lm_head`) are identical to the merged modules. Both sides use unfused q/k/v and gate/up. RoPE is rotate_half in both (orig:119-149, merged:129-158). There is no q/k permutation. The task's `original.about` makes no false "own format" claim. |
| A3 config fields | ok | Every MuP field is honored with the original's semantics: `attention_multiplier` replaces 1/sqrt(d) (merged:209, orig:216); `embedding_multiplier` multiplies the embeddings (merged:412, orig:446); `residual_multiplier` (merged:344/351, orig:334/344); `logits_scaling` is **multiplied**, not divided as in Granite (merged:511, orig:730; the modular docstring says so); `use_post_norm` gives Peri-LN (merged:294-298, 343/350; orig:297-299, 331/341). `head_dim` is explicit. `rope_scaling` null gives default RoPE with theta 1e8. The dead fields (`attn_pdrop`, `embd_pdrop`, `resid_pdrop`, `summary_first_dropout`, `end_token_id`, `pretraining_tp`) are inert in both. I checked that the released config loads through `AutoConfig.for_model` and that the meta build gives 14,748,112,896 params, which equals `param_total`. |
| A4 call semantics | ok | Plain causal LM. There is no mode switch. `use_cache: false` in the released config doesn't affect grading (the tiny config has true, and the grader passes use_cache explicitly for the no-cache generation). |
| B5 derived equalities | ok | hidden = heads × head_dim: 6144 = 48×128 in the release, 64 = 4×16 in the tiny config ✓. attention_multiplier = 1/head_dim: 0.0078125 = 1/128, 0.0625 = 1/16 ✓. Heads divisible by kv heads: 48/8, 4/2 ✓. tie_word_embeddings false ✓. use_post_norm true ✓. The tiny config passes explicitly both fields the original's `__init__` derives (`head_dim`, `attention_multiplier`; orig configuration:212, 222). Note: `residual_multiplier` is 1.0 in both the release and the tiny config, so an implementation that ignores it would pass. That is a weak check, not a false failure, so there is nothing to fix. The other multipliers (10, 0.125, 1/16) are non-trivial. |
| B6 layer types | ok | There is one homogeneous decoder layer type. The tiny config has 2 layers with post-norms on. |
| C7 optional deps | ok | The image uses torch 2.11.0 with a matching torchaudio (Dockerfile:19, 27). This is not the torch 2.15 OSError case. |
| C8 original runs | ok | The remote code runs in the orig venv (transformers 4.52.4). The `LossKwargs`/`TransformersKwargs` fallback is at orig:50-53. I ran the grader's `check --impl remote:` and it worked (see D11). |
| D9 weight matching | ok | The layout is identical. The refgrade report shows reference_unused [], unfilled [], renamed 0. |
| D10 verifier time | ok | regression is [] (the PR touches only the new model plus auto files). The model's own tests use a tiny Granite-like model. Equivalence on the tiny config takes about 8 s in total (ref+check), well under the budgets. |
| D11 tolerance margin | ok | I ran `.cache/envkit/refgrade.sh hyperclovax` (8.5 s). Results: ok=True, logprobs 0.0, padded 0.0, generation equal with and without the cache, 27/27 modules equal. The comparison is bitwise, so the margin is unbounded. |

## Proposed fixes

None.

Optional, not a fix: add `"about"` with one sentence, "The released checkpoint loads into the merged model as-is:
same weight names as the remote code (post_norm1/post_norm2 per layer), rotate_half RoPE, no conversion." The remote
code already makes this obvious, so it is low value.

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

Hub remote code, transformers 4.52.4: all 4 modes ok; cached step max |diff| 1.8e-7; generation equal.
Cache-consistent: yes. Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
