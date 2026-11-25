# Env audit checklist (from the full28 Kimi runs, 2026-11-25)

Goal: no trial of the 28 published envs fails because of the env (prompt, tiny config, image, grader) rather
than the agent. Every item below caused (or nearly caused) a real false failure in full28. For each env, check
each item against the MERGED code (reference.patch + reference_fix.patch) and the RELEASED checkpoint, write a
verdict (ok / fix / n.a.) with evidence (file:line), and fix what's wrong in the env spec (`models/<m>.json`
about / tiny_config / reference_fix) -- not in shared files without telling the tf-envs session.

## A. Prompt facts must match the merged code (instruction.md + `about`)
1. **Padding**: what does the merged model do with `attention_mask`? The shared rule says: masks only attention
   scores via masking_utils; conv/recurrent layers zero padded states (apply_mask_to_padding_states); nothing
   else treats pads specially. Any deviation must be stated in `about`:
   - model takes no attention_mask at all (xlstm);
   - non-standard KV: compressed/pooled/selected entries -- does the mask apply to them? (deepseek_v4: compressed
     entries pooled with pads, never padding-masked; deepseek_v32: indexer adds the mask so pads never selected);
   - recurrent/conv layers that do NOT zero pads, or other special handling (MoE routing, pooling...).
2. **Checkpoint layout**: the released transformers checkpoint's weight layout vs the original's. If the merged
   code loads the released weights as-is (no conversion script), say so and give the layout facts that differ
   from the original (RoPE: rotate_half vs interleaved, q/k row permutation -- cwm; tensor shapes such as
   [N, D] vs [1, N, D] -- ovis2; fused vs split tensors). Never claim "in X's own format" unless true.
3. **Config fields the merged code ignores or reinterprets** (bailing_hybrid: partial_rotary_factor 0.5 ignored,
   rotary dim = qk_rope_head_dim). If honoring a released config field the obvious way gives a wrong model, say
   what the merged code does.
4. **Call semantics** the grader relies on: plain `model(input_ids, attention_mask)` and `generate` must be causal
   LM behaviour unless stated (hrm_text: prefix-LM bidirectional only when a prefix is marked). Any mode switch
   (prefix LM, token_type_ids, bidirectional prefill, use_cache defaults) must be explicit.

## B. Tiny config (tests/tiny_config.json)
5. Keeps every arithmetic relation of the released config that code may rely on (head_dim x
   partial_rotary_factor == rotary dim, hidden == heads x head_dim where true, kv_lora/rope dims, expert counts
   vs top-k, layer-type patterns incl. first/last special layers, window sizes vs sequence length used in
   grading). List the released config's derived equalities and check each one holds in the tiny config.
6. Exercises every layer type / branch of the released model (dense+MoE layers, every attention type, MTP
   modules if the merged model has them, shared experts...).

## C. Image / environment
7. `import torchaudio` (and other optional deps) either works or is absent -- never raises OSError (torch 2.15.0
   images: sarvam_mla, lfm3 need a rebuild with 9eed759).
8. The original runs (`run_original.py` / remote code) inside the image as the prompt says.

## D. Grader
9. Weight matching: an agent keeping the ORIGINAL's names/fusions/stacks must be matched (hrm_text: 4-way fused
   gqkv + two same-shape stacks; bailing: one name across layer types). If the original's layout differs from
   the merged one, re-grade a "kept the original layout" variant if cheap, or at least reason about it.
10. Verifier time on cpu-upgrade well under 3600 s for the oracle and for a failing model (blt timed out):
    regression tests on touched models + equivalence. Budgets now: regression 1200 s, ref 600 s, check 1500 s.
11. Tolerance margin: the reference's own fp32-vs-fp64 gap vs 1e-4 (bailing_hybrid: 4.8e-5, ~2x margin). Flag
    any env with margin < ~3x.

## Output
Per env: a table row (A1..D11 verdicts) + fixes made, in `candidates/env_audit/<m>.md`; summary in
`candidates/env_audit/SUMMARY.md` (owner session writes its own envs' rows).
