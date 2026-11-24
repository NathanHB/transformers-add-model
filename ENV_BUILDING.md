# Building a new env: checklist and known pitfalls

Lessons from building minimax_m2, deepseek_v4, blt and the tier-1 remote-code envs (minicpm3, hyperclovax,
mimo_v2_flash, solar_open, axk1, hunyuan_v1_moe, lfm3), plus the second batch (youtu, deepseek_v3/v2,
sarvam_mla, xlstm, ...). Each pitfall cost at least one wasted run. The fixes that live in shared code are
already in `build.py` / `task/tests/`; the rest are steps to follow.

## Workflow

1. **Pick the model.** `candidates/remote_code_census.md` ranks every model addition (original was Hub remote
   code, kind, review comments, GPU deps). Good envs: a text decoder (the grader compares log-probs), remote
   code that runs on CPU, a real review thread.
2. **Spec:** `python3 build.py new <pr>` writes `models/<m>.json` with TODOs. Check the model it picked (it
   prefers the model directory the PR creates; a PR that also edits a parent's modular file used to fool it).
3. **Pin the original:** the Hub repo at the **last commit before `merged_at`**. Check the repo history: vendors
   often migrate `main` to the native version after the merge (hyperclovax), so an unpinned download leaks the
   answer.
   - Add the post-merge commits and converted repos (`hf-internal-testing/...`, `*-hf`, tiny test repos) to
     `forbidden`.
4. **Original's venv:** pin the transformers version the remote code **actually** needs, not only the config's
   `transformers_version`. Check its imports: MiMo's config said 4.40.1 but it imports `masking_utils`
   (4.5x); Solar needs 4.57.3+ for `check_model_inputs()` as a factory; LFM3 needs 5.21.0. On CPU, force eager
   attention (`attn_implementation="eager"`) where the code guards `flash_attn`.
5. **Tiny config:** the same structure as the real config.json, tiny sizes. Keep structural relations the merged
   code hard-codes even if it ignores the keys (MiMo: hybrid pattern, sinks only on sliding layers, dense first
   layer). Make sure the tiny inputs actually exercise the paths: BLT's patching threshold had to move to 5.07
   because random weights make every entropy ≈5 and the released 1.33 made every byte its own patch, so the
   check passed trivially.
6. **Refcheck through the grader, never with homemade weights:**
   ```
   PYTHONPATH=<reference tree>/src <ref python> tasks/<m>/tests/grade.py ref tasks/<m>/tests/tiny_config.json <out>
   <original venv python> tasks/<m>/tests/grade.py check tasks/<m>/tests/tiny_config.json <out> <report.json> --impl remote:<original dir>
   ```
   The grader randomizes **every persistent tensor**, buffers included; a homemade randomization can leave a
   buffer at zero and hide a real difference. Example: A.X-K1's reference always adds `e_score_correction_bias`,
   which the original only uses for `topk_method == "noaux_tc"` (the release says "none"). It passed a homemade
   refcheck bitwise, then failed every agent under the grader. Also check `reference_unused` in the report:
   reference tensors with no counterpart are a red flag.
7. **Non-bitwise refcheck?** Rerun in strict float64 (`.cache/work/fp64tools/`, `models/<m>/refcheck_fp64.py`
   examples): float-ordering noise drops to about 1e-15, a semantic difference doesn't. All tier-1 residues
   (5.7e-6 to 9.5e-7) were noise.
8. **Reference fixes** (`models/<m>/reference_fix.patch` + `"reference_fix"` in the spec): only for genuine
   disagreements between merged code and original. Patch **the modular file and regenerate** the modeling file
   with the repo's converter (`PATH=<venv>/bin:$PATH PYTHONPATH=<tree>/src python utils/modular_model_converter.py
   --files <modular>`; it needs ruff on PATH and transformers importable, and silently half-writes files if
   either is missing). Then check the regenerated file equals the fixed one. Patching only the generated file
   makes the oracle fail `modular_conversion`. Fixes so far: lfm3 (partial RoPE with `rope_type: default`),
   axk1 (correction bias), blt (`num_hidden_layers` for `generate`), deepseek_v4.
9. **Original behaviour the merged code intentionally drops:** keep the reference and tell the agent. Hunyuan's
   remote code drops overflow tokens (expert capacity); the merged code, written with Tencent, routes every
   token. The `about` text says so, and `original.extra` ships a helper (`no_capacity_drop.py`) to run the
   original that way.
10. **GPU-only originals:** CPU stand-ins go in `models/<m>/original_extra/` (copied next to the original, never
    inside it): DeepSeek's tilelang kernels, BLT's xformers, MiMo's one-argument shim. `fla`/`mamba_ssm` imports
    at module level (kimi_linear, bailing_hybrid) need a stub module.
11. **Build and validate:** `python3 build.py <m>` then
    `python3 build.py validate <m> --python <ABSOLUTE path to a venv python with ruff>`. A relative path breaks:
    `verify.sh` cds into the repo. The no-op must score 0 and the oracle 1.
12. **Publish:** `infra/images.py create <m>`, check the Space and the dataset are **private**, secret-scan
    `tasks/<m>`, `hf upload` the task to the dataset. Wait for the image status to be exactly `RUNNING`: a
    rebuilt Space reports `RUNNING_BUILDING_STALE` while still serving the old image. Then launch.

## Pitfalls already fixed in shared code (don't reintroduce)

| symptom | cause | fix |
|---|---|---|
| oracle fails `modeling_structure` (TRF038) on recent trees | the oracle was the PR minus its tests | the oracle includes `tests/models/<m>/` (`build.py pr_files`) |
| oracle fails `regression` with a sibling model's tests | a model the PR adds (hunyuan dense) counted as "other model" | `verify.sh` only counts models that exist at the parent |
| `modular_conversion` rc=2 when the PR has no modular file (xlstm) | `--files` with an empty list | skipped when `modular` is empty |
| oracle fails `modular_regen_unchanged` on old trees (deepseek_v3) | `__pycache__` written by the converter | `diff -r -x __pycache__` |
| `grade.py ref` crashes (deepseek_v2, llama4) | complex `freqs_cis` in the debugger trace | complex tensors saved as `view_as_real` pairs |
| default ruff commands fail on recent trees | no `benchmark/` dir | spec uses `python utils/checkers.py ruff_check` / `ruff_format` where present |
| `modeling_structure` doesn't exist on 2025 trees | older tree | drop it from the spec's `repo_checks` |
| agents follow a wrong rule and fail | the prompt said convs get no padding handling | prompt: conv/recurrent layers zero padded states (`apply_mask_to_padding_states`) |
| first sandbox start times out on a new image | first pull of a big image | `job.sh` retries `SandboxError` |
| revise rounds cut at 4 h | agent timeout | revise tasks get 6 h (7 h sandbox) |

## Things that look like agent failures but aren't

Check these before blaming the agent:
- **Identical failure numbers across independent trials:** suspect the env (reference, tiny config, weight
  matching). A.X-K1's two trials both failed at max |Δ| 4.91188399142349.
- **Padded-row failures:** check the prompt's padding rule against what the merged code does.
- **`config_attributes` failures:** agents add dead fields to the check's allowlist; the grader runs the starting
  commit's script, so the allowlist entry is ignored. The self-review variant's `checks` tool reports this.

## Working alongside other sessions

Several sessions build envs in this repo. Use your own `.cache/work/<m>-*` worktrees and `.cache/venvs/<m>-*`.
Don't edit `build.py`, `task/*`, `infra/*` or another session's models; ask the session that owns them.
`git worktree add` from `.cache/transformers` (blobless: some files need `git -C .cache/transformers show
<sha>:<path>` to fetch). Never `rm -rf` a path built from shell variables.
