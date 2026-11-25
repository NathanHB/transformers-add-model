# axk1 (A.X-K1, PR #46867, merge c27860a266) env audit

Sources: merged `src/transformers/models/axk1/{modular,modeling,configuration}_axk1.py` at c27860a266 (line numbers
refer to the merged modeling file), `models/axk1/reference_fix.patch`, original remote code
`.cache/original/A.X-K1@5c7dc16b2165/modeling_axk1.py` (`orig:`), `tasks/axk1/`.

Checks run (all under 1 min; scratch output in /tmp/axk1_audit):
- `grade.py ref` with the fixed reference (`.cache/work/axk1-fix`, axk1-ref venv).
- `grade.py check --impl remote:<original>` with the image's pin, transformers 4.55.4 (axk1-orig venv): **crash**,
  `DynamicCache.get_usable_length` (orig:1420).
- The same with 4.53.2 (ernie4_5_moe-orig venv): the forward runs, `generate` crashes on
  `DynamicCache.get_max_length` (orig:1641).
- The same with 4.46.3 (deepseek_v3-orig venv on torch 2.6, deepseek_ocr2-orig venv on torch 2.12): **ok, bitwise 0.0** on
  logprobs, the padded row and both generations.
- `grade.py check` of the unfixed merged PR (`.cache/work/axk1-ref`) against the fixed reference: **fails, max |Δ| 4.9119**
  (logprobs), 5.61 (padded row). Weights matched with nothing unused or unfilled.

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | The merged model uses `attention_mask` only through `create_causal_mask` (modeling:625). Its MoE routes every token (modeling:153-190), with no pooling, conv or recurrence. The original builds a 4D additive mask (orig:1437-1446, 828). The padded row matched bitwise in the remote check. |
| A2 checkpoint layout | ok | No conversion script ships. The released weights load as-is through `conversion_mapping.py:1813-1816`: the qwen2_moe expert stacking plus `post_mlp_layernorm` -> `mlp.post_mlp_layernorm`. RoPE is interleaved in both: the original reshapes `view(...,d//2,2).transpose` (orig:365-368), and the merged code uses `rope_interleave=True` by default (modeling:468). There is no q/k permutation. The checkpoint has `layers.0.post_mlp_layernorm.weight`, which the original creates but never uses on dense layers (orig:1165, 1219-1224). The merged code drops it, so impl_total = param_total - 7168. `about` makes no claim about the weight format. |
| A3 ignored or reinterpreted config fields | **FIX (via reference or prompt)** | `topk_method: "none"`: the original adds `e_score_correction_bias` only for `noaux_tc` (orig:412-415, 440-441). The merged router always registers a zero buffer and adds it (modeling:164,170). reference_fix.patch removes that use but keeps the buffer, so the grader randomizes it. A model built like the merged PR (inheriting `DeepseekV3TopkRouter`, the modular route the prompt encourages) gets the random bias copied in by name and **fails at 4.9119**, although it is exact on the real checkpoint, where the bias is absent and stays 0. Other fields are harmless: `moe_layer_freq` is dropped by the merged code but is 1 in both configs, and the merged code ignores `scoring_func` (sigmoid only), `ep_size`, `pretraining_tp`, `aux_loss_alpha` and `seq_aux`, which are inert at inference. |
| A4 call semantics | ok | Plain causal LM. No prefix or bidirectional mode. |
| B5 derived equalities | ok | Released config -> tiny config: max_pos/orig_max = 131072/4096 = 32 = factor (tiny keeps all three). `mscale_all_dim` 1.0 is nonzero, so the softmax-scale mscale² path is exercised. qk_nope == v_head_dim (128/128 -> 16/16). qk_rope = qk_nope/2 (64 -> 8). kv heads == heads (64 -> 4/4). Experts per group 24 >= 2 for the group top-2 sum (8/4 = 2, tiny). top_k <= topk_group x experts per group (8 <= 96; 2 <= 4). n_group/topk_group = 2 (8/4 -> 4/2). top_k > 1 for norm_topk_prob (2). `first_k_dense_replace` 1 < layers (3). n_shared x moe_inter is the shared expert size. Minor, not a false-failure risk: the tiny config makes hidden 64 == heads x v_head_dim (4x16) and q_lora_rank 24 == qk_head_dim 24, coincidences the released config doesn't have (7168 vs 8192; 1536 vs 192). They could let a hidden/heads mix-up pass. Optional: hidden_size 48 or q_lora_rank 20. |
| B6 layer types | ok | Dense layer 0, MoE layers 1-2 (shared expert + group routing), and MLA with q-LoRA. The release has no MTP (no `layers.61.*` in the index, no `num_nextn_predict_layers`). |
| C7 optional deps | ok | Image torch 2.13.0. The Dockerfile doesn't install torchaudio (absent, not broken). Regression is []. |
| C8 original runs as the prompt says | **FIX** | The prompt says "written for transformers 4.55.4, installed in /opt/original/venv: run it there". On 4.55.4 any forward with `use_cache=True` crashes, and `config.use_cache` is true by default (`get_usable_length`, orig:1420). Cached `generate` also needs `get_max_length` (orig:1641), which is missing in 4.53.2 too. On 4.46.3 the whole grader check passes bitwise. The agent can't compare cached generation against the original as the prompt asks. |
| D9 weight matching (original layout) | ok | The remote check with the original's layout (per-expert ModuleList, layer-level `post_mlp_layernorm`) matched: renamed experts and the norm. The unused layer-0 norm is "unfilled" and harmless. The remaining risk is the bias buffer in A3. |
| D10 verifier time | ok | Regression [] (axk1 tests only). The validate log has equivalence at about 5 s and the full verify at 58 s. |
| D11 tolerance margin | ok | The fixed reference vs the original (4.46.3, fp32) is 0.0, bitwise. No float-ordering residue, so the margin to 1e-4 is wide. The fp64 gap wasn't measured separately; it isn't needed given the bitwise match. |

## Proposed fixes

### C8: the original's transformers pin (models/axk1.json `original`)
```diff
-  "requirements": ["transformers==4.55.4"],
+  "requirements": ["transformers==4.46.3"],
```
and in `original.about` replace
`The remote code was written for transformers 4.55.4, which is installed in `/opt/original/venv`: run it there.`
with
`The remote code needs an older transformers than its config's `transformers_version` (4.55.4): it calls `DynamicCache.get_usable_length` / `get_max_length`, removed later, so transformers 4.46.3 is installed in `/opt/original/venv`: run it there.`
(Verified with 4.46.3 on torch 2.6 and 2.12. The image pins torch 2.13.0, so confirm in `build.py validate`. This
needs an image rebuild.)

### A3: the score-correction bias (choose one)
1. Preferred, reference side: in `models/axk1/reference_fix.patch`, also stop registering `e_score_correction_bias` in
   `AXK1TopkRouter` (override `__init__` in modular, regenerate). Guard `AXK1PreTrainedModel._init_weights`
   (`init.zeros_(module.e_score_correction_bias)` would raise). Drop the name from `_keep_in_fp32_modules_strict`.
   The reference then has no random bias to copy, and an agent's dead zero buffer stays at 0, as on the real
   checkpoint. Fidelity is unaffected, because impl_total counts parameters only.
2. Minimal, prompt side: append to `original.about`:
   `Its config has `topk_method: "none"`: the original's router adds no score-correction bias (`e_score_correction_bias` exists only for `noaux_tc`, and the checkpoint has none). Don't add one to routing: the grader fills every weight and buffer with random values, so an unused-in-the-original bias would change routing.`
