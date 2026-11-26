# blt env audit (A1..D11)

Merged code: `ddfa3d4402` (`src/transformers/models/blt/modeling_blt.py`, lines below) + `models/blt/reference_fix.patch`
(`num_hidden_layers = max(encoder, decoder)` for generate). Original: facebookresearch/blt @4ae7a62
(`.cache/original/blt@4ae7a6259407`), run through `models/blt/original_extra/cpu_support/run_original.py`.
Grader inputs (`tasks/blt/tests/equivalence.py:64-69`): `randint(0, 260, (2, 300))` seed 1, row 1 left-padded by 37
with random (non-pad) ids under the mask. Row 0 contains EOS (2) at 73, BOE (0) at 119/167, BOS (1) at 248.

| item | verdict | evidence |
|---|---|---|
| A1 padding | **FIX** | `attention_mask` reaches only the local encoder/decoder byte self-attention (`create_causal_mask` 1109-1124, 1162). The entropy model is called without a mask (`self.patcher(input_ids, ...)` 1085-1092), so pads shape entropies and patch boundaries. Hash n-grams (896-948), patch pooling `scatter_reduce amax` (encoder `patch_reduce`) and both cross-attentions (`_prepare_patch_cross_attention_mask` 951-1026: patch membership only) see pads. The global transformer gets `attention_mask=None` (1134-1146), so pad patches stay visible. Measured on the grader's tiny config and inputs: changing the masked bytes' ids moves row1_real by **5.15**. Passing the mask to the entropy model, as the shared rule suggests, moves row1_real by **2.91**. Both are far above 1e-4. The original takes no mask (`run_original.py:25`), so the agent follows the shared rule and fails the padded row. |
| A2 checkpoint layout | ok | The PR ships `convert_blt_weights_to_hf.py`, so "facebook/blt-1b ... in BLT's own format" is true. The conversion renames keys (wq→q_proj, w1/w3/w2→gate/up/down, attention_norm→input_layernorm, ...), fuses the per-n-gram hash tables into one `[n_tables*vocab, hidden]` embedding (210-241), puts the entropy model under `patcher.`, and moves `local_decoder.output` to top-level `lm_head`. It applies no q/k permutation. RoPE is interleaved in both: merged `rotate_half` pairs `x[::2], x[1::2]` (modeling 236-241) with `repeat_interleave` freqs (117), and the original uses complex `freqs_cis`. The refcheck converts weights the same way and passes at 1.9e-6. |
| A3 config fields | **FIX** (folded into A1 fix) | The merged code ignores `patcher_config.attn_bias_type: "local_block_causal"` / `attn_impl: xformers`: it uses plain causal attention, with no EOS document split and no sliding window. It also ignores `patching_device`, `realtime_patching`, `monotonicity` and `patching_threshold_add`, and accepts `patching_batch_size` without using it. In the original, `local_block_causal` restarts attention after every EOS (`bytelatent/model/utils.py:147-153`, `local_models.py:259-267`; global tokens marked by EOS in `model/blt.py:1000-1003`). Measured: original vs reference on the grader's row 0 differs by **4.69**, starting at position 74, right after the EOS at 73. With ids 0-3 replaced, the difference is 2.9e-6. The original's Patcher also flattens the batch into one stream (`data/patcher.py:85-98`, chunk = entropy max_seqlen = 512 tiny). Measured original batched vs per-row on grader-like rows: row 2 differs by **2.70** (2.29 on the 40-token generation prompt). The reference patches per row. Neither fact is in `about`: run_original's docstring mentions both, but as facts about the original, which "wins" per the prompt. The window (512) exceeds SEQ 300, so it is harmless. |
| A4 call semantics | ok | The forward is plain causal LM. The reference's cached and uncached generations differ (`reference_cache_consistent: false`, `.cache/logs/blt-oracle/equivalence.json`). The grader accepts either for the cached run and requires uncached == reference uncached, which a faithful full-recompute model meets. |
| B5 derived equalities | ok | Released → tiny: enc.hidden == dec.hidden (1024 → 64 ✓); enc/dec `hidden_size_global` == global.hidden (2048 → 128 ✓); enc.hidden × cross_attn_k == global.hidden (1024·2 = 2048 → 64·2 = 128 ✓, so no `token_embedding_projection`, as in 1B); cross_attn_k equal top/enc/dec (2 ✓); head_dim global = 2 × local (128/64 → 32/16 ✓); intermediate = 8/3·hidden rounded up to a common multiple_of (256 → 32; refcheck's `multiple_of` finds one ✓); vocab 260 everywhere ✓; kv heads null ✓; rope_theta patcher 1e4 / others 5e5 ✓; tie false ✓. The threshold changed on purpose (1.335 → 5.074): on the grader input, rows get 180/178 patches of length 1-7 (non-trivial). max_pos 512 > SEQ 300 ✓. |
| B6 layer types | ok | The tiny config has entropy model (2 layers), local encoder 2 layers with `cross_attn_all_layers: false` (cross-attn only after the last layer, distinguishable from "all", unlike the release's 1 encoder layer), global 2 layers, and decoder 2 layers with cross-attn on all of them. Hash tables: 3 group sizes, 1 function (release: 6 sizes, 1 function). Minor: the release has enc layers (1) ≠ dec layers (9); the tiny config has 2 = 2, so a cache bug sized off encoder layers wouldn't show. That is no false-failure risk. |
| C7 optional deps | ok | `tasks/blt/environment/Dockerfile:18-24`: no torchaudio installed (absent, not broken). Regression list is empty. |
| C8 original runs | ok | Ran `run_original.py` via refcheck locally (`.cache/blt-orig-venv`) on CPU in seconds. The image ships `original/blt` + `original/cpu_support` and a venv with torch 2.8 cpu, pydantic, hf-hub 0.30, safetensors, numpy (Dockerfile:27-30). |
| D9 weight matching | ok | Tested: reference model restructured to the original's layout (3 separate hash tables `encoder_hash_tok_embedding.tables.{0,1,2}` instead of one fused table, entropy model under `entropy_model.` instead of `patcher.`), run through `grade.cmd_check`: matched, max_abs 0.0, 32 assignments, nothing unused or unfilled. |
| D10 verifier time | ok (note) | `env.json` regression = [], so only models the agent touches get tests. Local oracle verify takes 47 s in total; `grade.py ref` takes 3.7 s; check with original layout takes 5.8 s (32 assignments). Worst case of the 1500-assignment resolve budget at about 0.05-0.1 s/forward is about 75-150 s. The full28 timeout must come from agent-specific work (a slow or hanging model in generate, or a touched model's tests). **Note:** `tasks/blt/tests/verify.sh` (built Nov 24) predates 926a8fe and has no budgets (`grep -c 1200` = 0). Rebuild/republish blt (and any other task built before 926a8fe) to get them. |
| D11 tolerance margin | ok | Original vs reference in fp32: 1.9e-6 (refcheck, SEQ 96) and 2.9e-6 (SEQ 300, grader rows without ids 0-3), so the margin to 1e-4 is ≥ 35x. No fp64 run needed. |

## Proposed fix (models/blt.json, `original.about`)

Replace the ending

```
Run it with `/opt/original/venv/bin/python`
```

with

```
Run it with `/opt/original/venv/bin/python`. Three places where the transformers model (what the released transformers checkpoint computes, and what is graded) differs from BLT's code, and wins: (1) No document boundaries: BLT's local models and entropy model restart attention after every EOS byte (id 2, `local_block_causal`); the transformers model doesn't, so an EOS is an ordinary byte and every attention is plain causal over the whole row (compare with BLT on rows without ids 0-3). (2) Rows are independent: BLT's Patcher runs the entropy model on the batch flattened into one stream; the transformers model computes each row's entropies and patches from that row alone. (3) Padding, which overrides the general padding rule below: `attention_mask` masks only the local encoder's and local decoder's byte self-attention (causal mask from `masking_utils`). Everything else sees padded bytes as ordinary bytes and gets no padding mask: the entropy model (so pads shape the entropies and patch boundaries), the hash n-gram embeddings, the encoder's patch pooling, both cross-attentions (masked by patch membership only) and the global transformer (plain causal over all patches, positions 0..num_patches-1)
```

(The build template appends the final period.)

No tiny_config change needed. Separately, rebuild the task so verify.sh carries 926a8fe's budgets.

## C8b: the original in all four modes (forward +/- cache with a real decode step, generate +/- cache)

BLT's code has no KV cache: forward (run_original.logprobs) runs, 3x96 rows; generation exists only as `generate_nocache`. Cached modes n.a.
Cache-consistent: n.a. (no cache in the original). Verdict: ok, no pin change, no image rebuild.
Checked with grade.py's remote build (tiny config, random weights) in the pinned original venv (script: ~/.claude/jobs/1fdc4aad/tmp/c8b/).
