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
| oracle fails `regression` collecting gemma3n's processing tests in the image (nanochat) | `is_speech_available()` needs torchaudio, which the image lacked | Dockerfile installs `torchaudio==$torch` (best effort); rebuild images of envs whose regression covers audio-capable models |
| first sandbox start times out on a new image | first pull of a big image | `job.sh` retries `SandboxError` |
| revise rounds cut at 4 h | agent timeout | revise tasks get 6 h (7 h sandbox) |

## Second batch (youtu, deepseek_v3, deepseek_v2, minimax, sarvam_mla, xlstm, olmo_1124, ...)

Scripts used: `.cache/envkit/` (`mkvenvs.sh <m>`, `refgrade.sh <m>`, `params.py <m>`, `BRIEF.md`).

**Venvs and tooling**
- **macOS venvs:** `uv` has a global `exclude-newer = "7 days"`. With only the PyTorch CPU index, the resolver
  then finds no `filelock` and no macOS `+cpu` wheel, so install torch from PyPI locally. `git worktree add`
  with a relative path resolves against `.cache/transformers`, so always pass absolute paths.
- **params.py on old trees:** import the model class before `with torch.device("meta")`. transformers' lazy
  import inside the meta context crashes on 2025 trees (deepseek_v3, xlstm; torch._dynamo circular import).
- **Fidelity counts buffers:** it accepts parameters or parameters + persistent buffers. When the merged code
  makes a Parameter a buffer (DeepSeek's `e_score_correction_bias`), set `impl_total` = parameters + buffers so
  that both an original-faithful agent and the oracle match (deepseek_v3, sarvam_mla).

**Original venv: pick the transformers that runs the code, not the one in config.json**
- **deepseek_v3:** config says 4.33.1, but the code imports `cache_utils` (4.36+) and 4.33's tokenizers has no
  py3.12 wheel. Use 4.46.3, the version DeepSeek's own `inference/requirements.txt` pins.
- **deepseek_v2:** config says 4.39.3, but that version's `check_imports` rejects a `flash_attn` import that is
  guarded by `if is_flash_attn_2_available()`. 4.45.2 is the first version that skips guarded imports, and it
  runs the remote code unchanged through `trust_remote_code`.

**Tiny config**
- **Derived fields:** pass explicitly any field the ORIGINAL config derives in `__init__`. The grader's remote
  path applies tiny values as overrides after `__init__`, so derived fields keep the full-size values.
  youtu: `qk_head_dim`, `head_dim`. sarvam_mla: `q_head_dim`, `head_dim`.
- **Group routing:** deepseek_v2's `group_limited_greedy` with top-k 2 and `topk_group` 2 always picks the same
  experts as plain greedy. Use top-k 3 so routing actually differs. sarvam's remote MoEGate raises if
  `n_group`/`topk_group` are set, so leave them out.
- **YaRN:** keep `max_position_embeddings / original_max_position_embeddings == factor` (deepseek_v3), because
  later trees derive the factor from that ratio.
- **xlstm:** hidden 128 is the smallest size where the merged code's round-up-to-64 of qk/v dims agrees with the
  original's `int(dim * factor)`. Use `chunk_size` 64 so the 300-token input runs both the chunkwise and the
  recurrent paths.

**Reference fixes found**
- **deepseek_v2:** the yarn softmax-scale correction (mscale²) was missing. The modeling file was also stale
  against its modular file (`_supports_flash_attn_3`).
- **minimax:** the merged code rotated all of `head_dim` instead of `rotary_dim`, so the fix adds an
  `apply_rotary_pos_emb` override plus `partial_rotary_factor` in the tiny config. The decay buffers were
  persistent; the grader randomized them, which gave NaN.
- **xlstm:** `mlstm_chunkwise_parallel_fw_H` crashes on inputs of `chunk_size` or more tokens. The fix is the
  forward half of upstream #43209.

**GPU-only originals**
- **minimax:** the original always builds `MiniMaxText01FlashAttention2`. The fix is a CPU flash-attn (`flash_attn_func`,
  varlen, pad/unpad) injected through `get_class_in_module`. The original also ignores the padding mask in
  softmax layers and crashes in its own unpad path with GQA, so the shim masks padding by default, with a flag
  to restore the released behaviour.
- **xlstm:** mlstm_kernels has native-torch backends for every op, but it imports its Triton modules at load
  time. The fix is an import-only `triton` stand-in, injected only while mlstm_kernels/xlstm import, because
  torch._inductor mistakes a permanent one for real triton.

**Spec shapes**
- **PR without a modular file (xlstm):** `build.py new` can't detect the model and writes `TODO.json`, so
  rename it. verify.sh now skips `modular_conversion`.
- **Config-only PR (sarvam_mla):** the model is `SarvamMLAConfig(DeepseekV3Config)` plus auto mappings, so
  `architectures` must be `DeepseekV3ForCausalLM`. The prompt then names that class, which nearly gives the
  answer away. Open question for the user.
- **Renamed models (olmo2):** build under the name the PR added (`olmo_1124`). Use the checkpoint's config at
  its last pre-merge revision, which still says `olmo_1124`.
- **Original config not in transformers format, or in another layout (minimax):** use the converted `-hf`
  repo's config as `config`, so the oracle passes fidelity. The agent then sees the merged field names, so
  explain both configs in `about`.
- **GitHub originals (olmo_1124, xlstm):** install only what the model module imports (OLMo: `olmo/model.py`,
  pin pyarrow<19 with numpy<2), ship `run_original.py` under `extra`, and write a `refcheck.py` that maps the
  grader's random weights to the original's names. A deliberately wrong mapping (swapping up and gate) must
  FAIL.
- **Old trees:** drop missing check scripts (`check_modeling_structure`, `check_pipeline_typing`), set ruff to
  the tree's Makefile `check_dirs`, and set `debugger_builtin: false` for trees older than 2025-03.

**nanochat (GitHub original):**
- nanochat calls `F.rms_norm` without an eps, which means float32's machine epsilon. Set `rms_norm_eps` in the tiny
  config to 1.1920928955078125e-07; with 1e-6 the merged code and the original differ by 1.06e-4.
- The original stores its rotary tables in bf16 and asserts it. The runner's `fp32_rope` option no-ops exactly
  those two lines so the comparison can be tight.
- The config is the transformers conversion on the checkpoint's `refs/pr/1`. Forbid that ref and the converted
  test repos.
- Regression on gemma3n needs torchaudio (and librosa) in the ref venv and in the image; a shared Dockerfile fix
  was requested.

**cwm (GitHub original, gated checkpoint):**
- The model file only holds weights and args; the forward is fastgen (`cwm/fastgen/forward.py`). It needs
  xformers FA3 varlen with paged keys, Triton rope/paged_memcpy and `moodist` at import. All three got CPU stand-ins
  under `extra`; skip `forward.update_model` (MLA-only, asserts on CUDA stream capture).
- The released config is gated. `model_info` still gives `param_total`. The env's `config` was rebuilt from the
  PR's defaults plus public third-party copies; layer 63 is full attention (`global_last_layer`), unlike the PR's
  default pattern.
- The merged code had a bare `@check_model_inputs` where the tree's version is a factory, so every forward
  raised. The reference_fix is the modular converter's own output (upstream 776eea8612, 40 min after the merge).
- Weight mapping: un-permute q/k from rotate-half to interleaved RoPE. A negative test (window 33 instead of 32)
  shows the sliding window is really exercised.

**kimi_linear (remote code + CPU fla):**
- Every 4.57.x and 5.0.0rc0/rc1 crash at import on the remote code's `X | None` annotations (`@auto_docstring`):
  pin transformers 5.0.0.
- `original_extra/cpu_support/fla/` is a pure-torch stand-in for fla-core 0.4.0 (ShortConvolution,
  FusedRMSNormGated, chunk/recurrent KDA, gate, index helpers). The image puts nothing on the path, so `about`
  says to run with `PYTHONPATH=/app/original/cpu_support` and to force eager after build (the remote model sets
  flash_attention_2 in `__init__`).
- The remote gate adds `e_score_correction_bias` to `scores` in place, so routing weights include it; the merged
  router doesn't. The reference_fix follows the release; open question whether to keep it.
- Chunked KDA in float32 is noisy: the reference's own fp32-vs-fp64 gap is 4e-5 to 3e-4 depending on the tiny
  config. Choose sizes that keep it well under 1e-4 (KDA head_dim 32 gave 3.9e-5; 16 gave 1.3e-4), and avoid
  equal shapes across roles so weight matching can't swap them.

**Dropped: doge.** It has no usable original (see `candidates/envs_to_create.md`).

## Running evals (harness pitfalls)

| symptom | cause | fix |
|---|---|---|
| runs end early, some with an empty patch, pi log says "Context overflow recovery failed: summary hit the token cap" | pi only knows context window and output cap for models in its catalog; on the router as a custom OpenAI endpoint it assumes small defaults (Harbor 0.24 can't pass them) | `PI_PROVIDER=huggingface` in `infra/launch.sh` (pi's built-in HF provider, catalog limits) for catalog models; `CTX`/`MAX_OUT` need Harbor ≥ 0.27 |
| `no_upstream_leak` fails on a pi run for a GitHub URL in a docstring | leak_check recognised only Claude Code's Write/Edit as file writes | fixed: pi's write/edit count as writes too |
| agent saw no `self_review` output | it ran the tool with a 30–180 s timeout; output came only at the end | fixed: sections print as they finish, `checks` last; the prompt says to use a ≥ 20 min timeout |
| `*_temp_pattern__.py` files in unrelated models fail `other_models`/`regression` | the agent killed `utils/check_modular_conversion.py` (full-repo scan) with a short timeout | `scope` flags them; the prompt warns |
| a trial ends with "I'm sorry, but I can't help with that." and an empty patch | spurious model/provider refusal | re-run it; don't count it as a model failure |
| launch went to an old image | status `RUNNING_BUILDING_STALE` read as ready | wait for exactly `RUNNING` |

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
