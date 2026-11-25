# Env audit: hunyuan_v1_moe (Hunyuan-A13B, PR #39606, merge cf487cdf1f)

Sources: merged code `git show cf487cdf1f:src/transformers/models/hunyuan_v1_moe/{modular,modeling,configuration}_hunyuan_v1_moe.py`
(no reference_fix); original `.cache/original/Hunyuan-A13B-Instruct@290ddb9a56ed/` (`hunyuan.py`, `modeling_hunyuan.py`,
`configuration_hunyuan.py`, `model.safetensors.index.json`); released config = the instruction's config.json (identical to the
Hub config.json minus architectures/auto_map/torch_dtype/transformers_version); `tasks/hunyuan_v1_moe/tests/tiny_config.json`.
Line numbers: `modular:` = modular_hunyuan_v1_moe.py, `modeling:` = modeling_hunyuan_v1_moe.py, `orig:` = modeling_hunyuan.py.

| item | verdict | evidence |
|---|---|---|
| A1 padding | ok | Merged is LlamaModel + causal mask; attention_mask used only as the score mask (modeling:144-145, 485); MoE gate takes no mask (modular:116-130, 148-185). Original: same additive 4D mask (orig:697-702; hunyuan.py:281-290), position_ids default arange (hunyuan.py:~261). Only deviation is the original's expert-capacity drop (orig:73-140, capacity `max(topk, topk*T//E)`), which lets pads displace real tokens; the `about` states it, says the merged model routes every token, and ships `/app/original/no_capacity_drop.py` (present in tasks/hunyuan_v1_moe/environment/original/). Prompt rule ("don't drop ... in MoE routing") matches merged. |
| A2 checkpoint layout | ok | Hub index names (model.safetensors.index.json, 17 patterns) == merged names == key_patterns.json: `mlp.gate.wg`, `mlp.shared_mlp.*`, `mlp.experts.N.{gate,up,down}_proj`, `self_attn.{q,k,v,o}_proj`, `self_attn.{query,key}_layernorm`; no lm_head (tied). No conversion script; loads as-is. RoPE rotate_half in both (orig:372-403, modeling uses llama apply_rotary_pos_emb); no q/k permutation; separate q/k/v in both, no fused tensors. QK-norm after RoPE in both (orig:676-680, modular:87-89). The `about` makes no layout claim. |
| A3 ignored/reinterpreted config fields | ok (one tiny-config consequence, see B5) | Merged ignores: `moe_intermediate_size` (experts use `intermediate_size`, modeling:72-75), `num_shared_expert` (shared MLP = 1x intermediate_size; original uses `intermediate_size*num_shared_expert[0]`, orig:414), `attention_head_dim` (uses `head_dim`; original uses hidden/heads, orig:544), `use_qk_norm`/`use_mixed_mlp_moe` (always on), `use_cla`/`cla_share_factor` (no CLA), `norm_topk_prob` (always normalizes, modular:157), `routed_scaling_factor`, `moe_drop_tokens`, `moe_layer_num_skipped`, `pretraining_tp`. Per-layer `moe_topk[layer_idx]` vs original `moe_topk[0]` (orig:465). Every one of these either is also ignored by the original or has a released value equal to the hard-coded behaviour (3072==3072, 1 shared, 128==128==4096/32, qk_norm true, mixed true, cla false, norm_topk true, scale 1.0, all topk 8), so honouring them the obvious way gives the right model on the release. Dynamic-NTK-alpha base `theta*alpha^(d/(d-2))` identical (modular:227-232 vs orig:358). `@dynamic_rope_update` with type "dynamic" would recompute inv_freq with the standard NTK formula past max_position_embeddings; not reached by grading (tiny mpe 4096). |
| A4 call semantics | ok | Plain causal LM (LlamaForCausalLM); no prefix/bidirectional mode, no token_type_ids. Grader's generate prompt is unpadded, so the original's mask-derived position_ids in prepare_inputs_for_generation (hunyuan.py:546-549) are irrelevant. |
| B5 derived equalities | **FIX** | Release equalities: hidden/heads = head_dim = attention_head_dim (128) -- tiny 64/4=16=16=16 ok; len(moe_topk)=len(moe_intermediate_size)=len(num_shared_expert)=num_hidden_layers (32) -- tiny 3 ok; vocab_size=org_vocab_size -- tiny 512=512 ok; heads % kv_heads -- 4/2 ok; **intermediate_size == moe_intermediate_size[i] (3072 == 3072) -- tiny 64 vs [32,32,32] BROKEN**; shared size intermediate*num_shared[0] = 3072 -- tiny 64 ok; dense_list[0]==hidden (4096) -- tiny [4096,0] vs 64, but dense_list is only for the classification head (add_classification_head false), harmless. Consequence: an agent that sizes routed experts from `moe_intermediate_size` (correct on the released checkpoint: same 3072) gets 32-wide experts on the tiny config, unfilled/mismatched weights, and fails equivalence. The original itself ignores moe_intermediate_size, so a faithful port passes, but the tiny config should not punish a release-equivalent reading. |
| B6 layer types | ok | Release: one layer type (every layer MoE: num_experts 64>1, moe_layer_num_skipped 0; GQA + QK-norm + alpha RoPE + shared expert; CLA off). Tiny: 3 MoE layers, 8 experts top-2 (normalization exercised), shared expert, qk norm, alpha 1000 RoPE on head_dim 16, GQA 4/2. |
| C7 optional deps | ok | Dockerfile installs torch==2.8.0 + torchvision, no torchaudio (absent -> ImportError, not OSError); regression list empty. |
| C8 original runs | ok | /opt/original/venv with transformers==4.55.4 (Dockerfile:28-30); refcheck re-run today (below) loads the remote code from_config in the orig venv with eager. |
| D9 weight matching | ok | Original names are identical to the merged names, no fusions/stacks. Many tensors share shape [64,64] in the tiny config (q/o proj, expert & shared gate/up/down) but Matching tries same-shape options (equivalence.py:112-130); name-identical agents match trivially. |
| D10 verifier time | ok | Oracle verify ~60 s total (.cache/logs/hunyuan_v1_moe-oracle/details.json: equivalence 4 s, copies 17 s, review 20 s); regression []. Note: .cache/work/hunyuan_v1_moe-validate.log (09:36) shows an older oracle failing `regression`; the later run (.cache/logs/hunyuan_v1_moe-oracle, 09:39) has reward 1, 17/17, no regression step (sibling hunyuan_v1_dense fix in verify.sh). |
| D11 tolerance margin | ok | Re-ran models/hunyuan_v1_moe/refcheck.py (orig venv + no_capacity_drop vs merged tree, fp32): max logprob diff 9.54e-07 batch / padded / unpadded row -> ~100x margin vs 1e-4. Oracle vs reference 0.0. refcheck_fp64.py `orig` fails in the 4.55.4 venv (`torch.finfo(float64).min` mask overflow in _prepare_4d_causal_attention_mask) -- not needed given the 1e-6 fp32 gap. |

## Proposed fix

B5 -- `models/hunyuan_v1_moe.json`, `tiny_config` (and hence tasks/hunyuan_v1_moe/tests/tiny_config.json after rebuild):

```diff
-  "moe_intermediate_size": [32, 32, 32],
+  "moe_intermediate_size": [64, 64, 64],
```

Restores the release identity `intermediate_size == moe_intermediate_size[i]`. The merged code (and the original) ignore
`moe_intermediate_size`, so reference outputs, oracle and refcheck are unchanged; only release-equivalent agent readings stop
failing. No re-validation of numbers needed beyond a rebuild.

Optional hardening (not required): with hidden 64 == intermediate 64, q_proj/o_proj and every MLP matrix are [64,64]. If
an agent renames weights, matching relies on trying shape-equal options. Setting `intermediate_size: 96` and
`moe_intermediate_size: [96, 96, 96]` would separate the roles but changes reference tensors, so it would need a refcheck
and validate rerun.
