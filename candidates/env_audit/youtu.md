# Env audit: youtu (Youtu-LLM-2B, PR #43166)

Merge `be875640` (no reference_fix). Merged modular: `YoutuConfig(DeepseekV3Config)`, DeepseekV3 MLA attention, Llama
layers and Qwen3 MLP. Original: tencent/Youtu-LLM-2B remote code @32bca2ed, run with transformers 4.56.0.

**Result: no FIX items. The spec is unchanged.**

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | Dense MLA decoder. The mask is used only for the causal attention mask (masking_utils). There are no MoE, conv or recurrent layers. Refgrade padded: 0.0 (bitwise). |
| A2 checkpoint layout | ok | The PR has no converter and no conversion mapping. Refgrade against the remote code has `renamed 0`, `unused []` and `unfilled []`, so the names are identical (q_a_proj / q_a_layernorm / q_b_proj / kv_a_proj_with_mqa / kv_a_layernorm / kv_b_proj / o_proj, gate/up/down_proj). `rope_interleave: true` is applied inside the forward on both sides, not by permuting weight rows (bitwise-equal logits). The `about` makes no layout claim. |
| A3 config fields | ok | `num_key_value_heads` is unused by MLA on both sides. `initializer_range` / `embedding_initializer_range` are null and derived, but they are init only (the grader randomizes). `mlp_bias` is forced False in the original and false in the release. `rope_theta` + `rope_scaling: null` give default RoPE in both, and the tree's rope_parameters standardization accepts them (fidelity passes in validate). `model_type: "youtu_llm"` in the shown config vs `youtu`: `AutoConfig.for_model("youtu", **config)` was validated (oracle fidelity passes). |
| A4 call semantics | ok | Plain causal LM. Refgrade generation is equal with and without the cache. |
| B5 derived equalities | ok | The original's `__init__` derives `qk_head_dim` = nope + rope and `head_dim` = `qk_rope_head_dim` (orig configuration_youtu.py:156-157). The remote path applies tiny overrides after `__init__`, so both are passed explicitly: `qk_head_dim` 24 = 16+8 ✓ (release 192 = 128+64), `head_dim` 8 = `qk_rope_head_dim` 8 ✓ (release 64). Other relations: `v_head_dim` = `qk_nope_head_dim`: 128=128, 16=16 ✓. `qk_nope_head_dim` = 2 × `qk_rope_head_dim`: 128=2×64, 16=2×8 ✓. hidden = heads × `v_head_dim`: 2048 = 16×128, 64 = 4×16 ✓. kv heads = heads: 16=16, 4=4 ✓. `q_lora_rank` set (1536, 32), so the q LoRA path is used ✓, and q_lora_rank < hidden in both ✓. `kv_lora_rank` < hidden: 512<2048, 16<64 ✓. `rope_interleave` true ✓. `tie_word_embeddings` true ✓. `attention_bias` / `mlp_bias` false ✓. `rope_scaling` null ✓ (no yarn mscale). Not kept: `kv_lora_rank` / `v_head_dim` = 4 in the release vs 1 in the tiny config, and intermediate/hidden = 3 vs 2. No code relies on either. |
| B6 layer types | ok | One layer type (MLA with q-LoRA + dense SwiGLU MLP), 2 layers. There are no MoE, MTP or special first/last layers in the release. |
| C7 optional deps | ok | torch 2.10.0. This is not the torch 2.15 OSError case (recorded, already checked). |
| C8 original runs | ok | Refgrade `check --impl remote:` in the 4.56.0 venv: ok=True. |
| D9 weight matching | ok | The original layout equals the merged layout (renamed 0). The remote regrade is bitwise (logprobs 0.0, padded 0.0). |
| D10 verifier time | ok | regression is []. Previous local validate: equivalence about 37 s cumulative (oracle) and 56 s (no-op). The whole verifier is about 1 min. Refgrade took 10 s. |
| D11 tolerance margin | ok (17×) | The reference's own fp32-vs-fp64 gap is 5.85e-6 (full) and 5.02e-6 (padded real), with strict float64 on the grader's weights and inputs. The margin vs 1e-4 is 17×. |

## Fixes

None. Validate (previous, unchanged spec): no-op 0, oracle 1.

Note (not a false-failure risk): the shared prompt template says the weights "are hundreds of GB". For a 2B model
that is wrong but harmless (shared `task/instruction.md` text).
