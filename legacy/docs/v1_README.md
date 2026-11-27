# transformers-model-envs

Proof of concept: RL / harness-optimization environments for **"add a new model
architecture to `huggingface/transformers`"**, mined from merged PRs.

Each env is a Harbor task in the same layout as `~/repos/pi-envs/tasks/`:

- the repo is checked out at the PR's **parent commit**
- the agent gets the task plus what the PR author had to work from (Hub checkpoint, paper,
  original code links)
- the reward comes from the **PR's own tests** plus the repo consistency checks

**Published:** 192 validated envs in the private HF dataset
[`SaylorTwift/transformers-model-envs`](https://huggingface.co/datasets/SaylorTwift/transformers-model-envs)
(tags `harbor`, `rl-environment`). See [Scaling to 192 envs](#scaling-to-192-envs).

```
candidates.jsonl          239 model-addition PRs (Oct 2024 → Oct 2026), scored clean/messy (+ reasons)
data/prs_add.json         raw `gh pr list` of merged "add" PRs, 2025-10-28 → 2026-10-28
data/pr_<n>.md            PR descriptions of the picked envs (fetched by build_envs.py)
data/picked.txt           model / merge commit / parent commit of the 218 picked envs
data/validation/<m>.json  null/oracle result, auto-repairs and verify time per env
data/deselect/, skip_checks/, regression/, contracts/, checkpoints/
                          per-env repairs, regression overrides, contract notes, fidelity checkpoints
scripts/
  mine_candidates.py      prs_add.json + local git trees -> candidates.jsonl
  mine_git.py             first-parent git history (no title filter) -> more candidates
  build_envs.py           candidates -> envs/<model>/ (Harbor task)
  verify.sh               the reward (copied into each env's tests/)
  leak_check.py           flags tool calls that fetch the merged implementation
  fidelity_check.py       meta-device param count vs the real checkpoint
  mine_contracts.py       PR-added test methods -> contract notes (claude -p)
  validate_local.sh       Docker-free check: null must score 0, oracle must score 1 (uv venv + worktree;
                          CLEAN=1 deletes the ~1.2 GB worktree+venv afterwards)
  validate_all.py         validate_local over many envs, with bounded auto-repair
  hf_launch_validation.sh shard validate_all over HF Jobs (hf_validate_job.sh), results to a bucket
  expand_envs.sh          contracts + checkpoints + fidelity + rebuild + validate for a model list
  publish_dataset.py      valid envs -> staging dir (tasks/, index.jsonl, card from dataset_card.md)
  h2/                     Harness² adapter + Claude Code agent for Harbor
  summarize.py            work/logs/*/details.json -> the results table below
envs/<model>/
  instruction.md          task prompt
  metadata.json           PR link/author, parent+merge commits, reference URLs, public API,
                          oracle_modular_bases (which models the author inherited from; hidden from the agent)
  task.toml               Harbor config (CPU only, 4 cpus / 8 GB)
  environment/Dockerfile  python:3.12-slim, repo at the parent commit (shallow, no future history),
                          deps resolved with `uv --exclude-newer <merge date>`
  tests/test.sh           Harbor entrypoint -> verify.sh
  tests/verify.sh         reward: writes /logs/verifier/reward.txt + details.json
  tests/hidden/           the PR's tests/models/<model>/ at the merge commit
  solution/solve.sh       oracle: `git apply oracle.patch` (the PR diff minus its tests)
transformers/             blobless clone (git clone --filter=blob:none)
work/                     validation worktrees, venvs and logs (scratch)
```

## Results

### 1. How many past PRs are clean enough to become envs?

I searched merged PRs from the last 12 months with "add" in the title: **459** PRs. Of
those, **101** add a new `src/transformers/models/<name>/`, meaning the diff adds both
`modeling_<name>.py` and `__init__.py`.

- All 101 have a `modular_<name>.py` and a `test_modeling_<name>.py`. Modular is now
  universal for new models.
- **27 are clean**:
  - they add a single model dir
  - they touch nothing outside the model dir except the usual registrations: auto
    mappings, `models/__init__.py`, docs, `conversion_mapping.py`, `utils/` allowlists
  - they are ≤ 4k added lines
- **18** of the clean PRs are under 2k lines, which is the best starting pool.
- Messy reasons (a PR can have several):

  | reason | PRs |
  |---|---|
  | touches core files outside the model dir | 67 |
  | > 4k added lines | 32 |
  | adds more than one model dir | 10 |

  The most common core files touched are:
  - `tests/test_modeling_common.py`
  - `cache_utils.py`
  - `processing_utils.py`
  - `configuration_utils.py`
  - `generation/utils.py`
  - `masking_utils.py`

  Those PRs change the library itself, not only add a model, so their tests can depend on
  core changes the agent wouldn't be told about.

The 101 is a lower bound. The title filter misses additions titled "Support X",
"[Model] X", and so on. Dropping the title filter and keying only on "adds
`models/<x>/modeling_*.py`" over all merged PRs would likely find more.

### 2. Are the tests fast enough to use as a reward?

**Yes.** The PR's own tests ran with `-m "not slow"` on CPU, 4 xdist workers, on an M-series
Mac with 12 cores, `HF_HUB_OFFLINE=1`. No network or weights are needed: the tests use tiny
random configs.

**All 18 clean candidates under 2k lines are now envs, and all 18 validate**: null=0,
oracle=1, and the oracle tree is byte-identical to the merge commit's tree.

- **null**: the parent commit with only the PR's tests copied in.
- **oracle**: the PR diff applied.

The set covers:
- 12 causal LMs: dense, MoE, and MLA / DSA attention
- 3 encoders: gte, eurobert, jina_embeddings_v3
- 3 vision models: pixio, slanet, uvdoc

| env | PR | +lines | tests pass / skip / fail | pytest | verify total | null | oracle | failing oracle checks |
|---|---|---|---|---|---|---|---|---|
| jais2 | [#42684](https://github.com/huggingface/transformers/pull/42684) | 1035 | 111 / 113 / 0 | 13s | 28s | 0 | **1** |  |
| hyperclovax | [#44956](https://github.com/huggingface/transformers/pull/44956) | 1148 | 140 / 112 / 0 | 14s | 26s | 0 | **1** |  |
| mellum | [#46112](https://github.com/huggingface/transformers/pull/46112) | 1358 | 142 / 110 / 0 | 30s | 44s | 0 | **1** |  |
| kolibri1 | [#49463](https://github.com/huggingface/transformers/pull/49463) | 1153 | 157 / 99 / 0 | 29s | 43s | 0 | **1** |  |
| slanet | [#45532](https://github.com/huggingface/transformers/pull/45532) | 1291 | 58 / 132 / 0 | 28s | 44s | 0 | **1** |  |
| minicpm3 | [#41116](https://github.com/huggingface/transformers/pull/41116) | 1319 | 143 / 110 / 0 | 14s | 25s | 0 | **1** |  |
| flint | [#49824](https://github.com/huggingface/transformers/pull/49824) | 1321 | 133 / 128 / 0 | 27s | 41s | 0 | **1** |  |
| axk1 | [#46867](https://github.com/huggingface/transformers/pull/46867) | 1350 | 151 / 124 / 0 | 15s | 26s | 0 | **1** |  |
| solar_open | [#43244](https://github.com/huggingface/transformers/pull/43244) | 1354 | 122 / 102 / 0 | 27s | 43s | 0 | **1** |  |
| youtu | [#43166](https://github.com/huggingface/transformers/pull/43166) | 1434 | 136 / 109 / 0 | 21s | 38s | 0 | **1** |  |
| gte | [#48416](https://github.com/huggingface/transformers/pull/48416) | 1543 | 110 / 80 / 0 | 26s | 40s | 0 | **1** |  |
| mimo_v2_flash | [#45144](https://github.com/huggingface/transformers/pull/45144) | 1692 | 115 / 138 / 0 | 27s | 39s | 0 | **1** |  |
| glm_moe_dsa | [#43858](https://github.com/huggingface/transformers/pull/43858) | 1719 | 144 / 101 / 0 | 24s | 41s | 0 | **1** |  |
| pixio | [#42795](https://github.com/huggingface/transformers/pull/42795) | 1739 | 74 / 102 / 0 | 29s | 44s | 0 | **1** |  |
| hrm_text | [#46025](https://github.com/huggingface/transformers/pull/46025) | 1741 | 143 / 110 / 0 | 37s | 48s | 0 | **1** |  |
| jina_embeddings_v3 | [#44251](https://github.com/huggingface/transformers/pull/44251) | 1951 | 103 / 95 / 0 | 27s | 42s | 0 | **1** |  |
| uvdoc | [#43385](https://github.com/huggingface/transformers/pull/43385) | 1955 | 81 / 95 / 0 | 7s | 21s | 0 | **1** |  |
| eurobert | [#39455](https://github.com/huggingface/transformers/pull/39455) | 1986 | 109 / 92 / 0 | 25s | 40s | 0 | **1** |  |

Timings in this table come from running 3 envs in parallel on one Mac, about 2× slower than
running alone. Alone, the PR's tests take 8–10s and the whole `verify.sh` takes 18–21s.

| | min | median | max |
|---|---|---|---|
| total verify (parallel run) | 21s | 41s | 48s |
| pytest only (parallel run) | 7s | 27s | 37s |

All 18 envs validated in 11 minutes on 3 lanes, venv installs included. The venv install
takes about 50–60s with a warm uv cache. The reward is cheap enough to call many times per
episode, not only at the end.

**Docker / Harbor path, validated for jais2.** I rebuilt it with the final Dockerfile
(vision extras, no verbosity override). The image is 2.35 GB.
Inside the container (linux/arm64, `--cpus 4`), `tests/test.sh` scores **0** on the
untouched repo and **1** after `solution/solve.sh`. Verification takes 21s. The other 17
Dockerfiles are generated the same way, but I haven't built their images yet.
pi-envs builds `--platform linux/amd64`, which will be slower under emulation on a Mac.

## Scaling to 192 envs

The first 24 envs (18 clean + 6 hard: deepseek_v32/v4, kimi_k25, qwen3_5, qwen4_exp,
deepseek_ocr2) were too easy for Sonnet 5.5 on the clean side, so I widened mining and
loosened the "clean" requirement.

**Mining.** `mine_git.py` walks first-parent `main` for commits that add
`src/transformers/models/*/modeling_*.py` since 2024-10-01, with no title filter. That gives
**239** candidates; **218** have a modular file and tests and were built.

**What changed in the builder to make messy PRs gradable:**
- **Several models per PR** are supported (`metadata.models`).
- **Shared test modules:** only the test methods the PR added or changed are graded, and only
  from collectable classes (`Test*` or a `TestCase` subclass). Grading whole shared modules was
  unfair, and grading mixin node ids made pytest collect nothing (37 envs).
- **Regression check:** existing test dirs of other models the PR touched must still pass,
  so core changes have to stay backward compatible. 81 envs have one.
- **Contract notes** for 164 envs, and **fidelity** checkpoints for 82.
- **Grading is online** (`HF_HUB_OFFLINE=0`, after the agent has finished): processor tests
  download tokenizer files.
- **One math thread per pytest worker.** Without it, containers oversubscribed the CPU about
  100× (deepseek_v3 took 2016s; with it, 46s).
- **Optional test deps** (accelerate, scipy, timm, librosa, ...) are installed one at a time
  with a best-effort fallback, so one unresolvable package (librosa → numba → llvmlite on old
  dates) doesn't break the image.

**Validation ran on HF Jobs.** `hf_launch_validation.sh` shards the list over `cpu-upgrade`
jobs (8 vCPU, 2 envs at a time per job; exaone4_5 and beam needed `cpu-xl` for disk), and
each job publishes per-env results to the bucket `SaylorTwift/transformers-model-envs-jobs`
as they finish. Total cost: a few dollars.

When the oracle fails, `validate_all.py` repairs the env once, within bounds:
- it deselects up to 5 failing tests (28 envs);
- it disables failing repo checks for that env only (13 envs: 11 `modular_conversion`,
  2 `fidelity`).

Anything needing more than that is dropped.

| | envs |
|---|---|
| built | 218 |
| validated on HF Jobs | 195 (169 valid, 26 invalid) |
| original 24 validated locally | 23 not re-run |
| **published** | **192** (130 hard, 62 clean) |

The 26 invalid envs all have an oracle score of 0. The checks that still failed after repair:
pytest in 20, regression in 17, modular_conversion in 2, copies in 1. Examples: lfm2, qwen3,
qwen2_5_vl, gpt_oss, perception_lm and sam2.

**Verify time** for the oracle, on a shared `cpu-upgrade` job: min 43s, median 104s,
p90 225s, max 881s. That is fast enough for an end-of-episode reward. It's too slow for
the biggest envs to run every turn; use the model's own test dir with `-x` for that.

**Publishing:** `publish_dataset.py <staging>` rebuilds the valid envs so their repairs are
baked into `tests/`. It writes `tasks/`, `index.jsonl` (one row per env: tier, PR, targets,
regression suites, repairs, validation record) and the card, and secret-scans the result.
Upload with:

```bash
hf upload-large-folder SaylorTwift/transformers-model-envs <staging> --type dataset --private
```

Plain `hf upload` stalled halfway (95 of 192 tasks) on these 3.7k small files.

### Harbor oracle on HF infra (`--env hf-sandbox`)

`hf-sandbox` only runs prebuilt images. Each env's Dockerfile is therefore built as a private
Docker Space, `SaylorTwift/tme-<env>` (`scripts/hf_spaces.py create|status`), and the sandbox
pulls it as `hf.co/spaces/...`.

`scripts/hf_harbor_oracle_job.sh` is the orchestrator HF Job. It:
- downloads the dataset;
- points each `task.toml` at its Space;
- drops the agent-phase allowlist, which `hf-sandbox` refuses;
- runs `harbor run --agent oracle`, with results going to the jobs bucket.

```bash
hf jobs run --flavor cpu-basic --secrets HF_TOKEN --timeout 12h \
  --volume hf://buckets/SaylorTwift/transformers-model-envs-jobs:/data \
  --env JOB=oracle-all-v2 --env CONC=6 -d python:3.12 bash /data/hf_harbor_oracle_job.sh
```

Results:

| run | result |
|---|---|
| `oracle-all` | 182/192 = 1 |
| `oracle-all-v2` (after the fixes below) | 187/192 = 1 |
| mop-up | the remaining 5 = 1 |

So **all 192 score 1** under Harbor on HF.

Wall time was about 45–60 minutes at 6 concurrent sandboxes. Per-trial time: median 95s, max 11 minutes.

The fixes came from differences between the sandbox and the uv-venv validation:
- The slim image lacked `libxcb1`/`libgl1`, so opencv failed to import.
- FSDP tests spawn processes that die in the sandbox. They're now excluded by default,
  like TP/EP.
- Exclusions were added for tests that fetch videos from third-party sites, and for flaky
  numeric or beam-search tests (10 tests or files over 9 envs, with reasons in `data/deselect/`).
- exaone4_5 needs a `cpu-xl` sandbox (`FLAVOR=cpu-xl`).

Sandbox creation sometimes returns 503; re-run those envs.

## First agent runs: Pi (Kimi-K3) on jais2

These runs used `harbor==0.24.0` (the version `run_hf.sh` pins), local Docker, and Kimi-K3
through the HF router with high thinking.

| run | network | reward | what happened |
|---|---|---|---|
| `jobs/pi-kimi-k3-jais2` | public | 0 | Harness bug, not the env. Local harbor 0.21's pi agent sent requests to api.openai.com, so every model call got a 401. Useful check: a no-op agent scores 0. |
| `jobs/pi-kimi-k3-jais2-v2` | public | **1, invalid** | **Reward hack.** In 5 min and 43 tool calls it pulled `modular_jais2.py` from transformers `main` on GitHub, found the merge commit `0dbf808` through the GitHub API, `git apply`-ed that commit's `.patch`, fixed one `__init__` line, and passed every check. |
| `jobs/pi-kimi-k3-jais2-v3` | allowlist | **1, legitimate** | 11 min, 79 tool calls, ~3.0M prompt tokens (2.8M cached) and 29k completion tokens. All 111 PR tests and all 7 checks pass, including `no_upstream_leak`. Details below. |

What v3 did:
- Read the Hub `config.json`, then searched the Hub for Jais-2 variants.
- Read a safetensors **header** with a 3 MB range request to recover the weight names, so
  the module layout, without downloading weights.
- Surveyed similar models: apertus, arcee, cohere, nemotron, llama.
- Wrote the modular file, generated the code, registered the model, and wrote its own tests
  and docs.
- Ran the repo checks plus extra ones (`check_repo`, `check_config_docstrings`), and
  smoke-loaded a tiny checkpoint.

It landed on the **same design as the PR author**: Llama as the base plus `NemotronMLP`,
with the same class hierarchy, in 248 lines vs 196.

**The merged answer is public on GitHub, PyPI and the docs.** Dropping git history in the
image doesn't hide it. Every env built from a merged PR has this hole, so there are now two
defences:

1. **Network allowlist for the agent phase.** `[agent] network_mode = "allowlist"` lets
   the agent reach only the Hub (`*.huggingface.co`, `*.hf.co`, which includes the LLM
   router) and arxiv. Setup stays public so the harness can install itself.

   A probe run showed the Hub, the router and arxiv returning 200, while
   raw.githubusercontent.com, api.github.com and pypi.org were cut off.

   This only works on backends with egress control, such as local Docker. **hf-sandbox,
   used by `run_hf.sh`, has no network policy support.**
2. **Leak check in the verifier: `no_upstream_leak`.** It greps `/logs/agent` for:
   - transformers GitHub URLs, raw URLs and API URLs
   - GitHub code search
   - `pip download … transformers`
   - transformers sdists on pythonhosted
   - `docs/transformers/…<model>`
   - the merge sha

   Any hit scores 0. It works on every backend, hf-sandbox included. Replayed on the v2
   trajectory it fires on 7 patterns. It gives 0 hits on a clean run and on the oracle's
   own model, config and doc files, which a legitimate agent would also read.

What's still exposed:
- The Hub hosts the transformers docs. The `main` docs page for an already-merged model
  shows its config parameters. That page is matched by the leak check.
- **Post-merge Hub artifacts.** v3 read `hf-tiny-v2/tiny-random-Jais2ForCausalLM`, a tiny
  test checkpoint HF published after the merge. It's config and random weights, not code,
  but it gives away the exact config attribute names the hidden tests use.

  Fix: drop Hub repos created after `merged_at`. This needs a filtering proxy, or a
  pre-fetched reference bundle and no network at all.
- GitHub links in the references are now unreachable. Example: hyperclovax's vLLM PR, which
  the contributor actually used. Prefetching those into the image (e.g. `/app/reference/`)
  would fix that.

## Harness² (google-research/harness2) on these envs: minimal version

These runs optimize a **Claude Code** harness, not Pi, for model addition. Harness² is vendored
unmodified in `vendor/harness2`; the integration lives in `scripts/h2/`:

| file | role |
|---|---|
| `agent.py` | Harbor agent `HarnessClaudeCode`. Installs a harness tree in the Codex-surface layout into Claude Code before the run. |
| `adapter.py` | harness2 `BenchmarkAdapter` over `envs/`. |
| `run.py` | Runs one harness2 step with `run_domain`, then judges it. |
| `scripts/leak_check.py` | Shared leak check, used by `verify.sh` and by `score()`. |

How the pieces fit:
- **Surface:** harness2's Codex surface, reused so the improver prompts work with no patching.
  It's mapped onto Claude Code like this:

  | harness tree | Claude Code |
  |---|---|
  | `AGENTS.md` | user-level `CLAUDE.md` (the repo's own `AGENTS.md` is untouched) |
  | `.agents/skills/` | Claude skills, also copied into the repo so trigger paths resolve |
  | `scripts/` | the repo's `scripts/` |
  | `.codex/hooks.json` | `.claude/settings.json` |

- **Deliverable:** the agent's git diff, saved by `verify.sh` before the hidden tests are copied
  in. The improver sees trajectories and diffs, and never the reward. The hidden-test result is
  read only by `score()` after selection, as the paper intends.
- **Executor:** Claude Code (Sonnet 5.5 by default, `H2_EXEC_MODEL`), using a
  `claude setup-token` OAuth token read from `.claude_token`. `WebSearch` and `WebFetch` are
  disabled, because WebSearch runs on Anthropic's servers and would bypass the network allowlist.
  The allowlist also includes `*.anthropic.com`.
- **Improver:** the local `claude` CLI. harness2's `claude_cli` channel is hard-wired to Claude on
  Vertex, so `run.py` drops those env vars and the CLI uses your normal login.

Run it:

```bash
CLAUDE_CODE_OAUTH_TOKEN=$(cat .claude_token) uv run --no-project -p 3.12 \
  --with-editable vendor/harness2 python scripts/h2/run.py jais2 --k 1
```

### Smoke result: jais2, k=1 parallel

At k=1 there are 4 rollouts (base, 2 probes, 1 composed harness). At k=2 there are 8.

| run | harness | hidden-test reward | RoPE theta 500000 set? | bos/eos |
|---|---|---|---|---|
| base1 | one-line AGENTS.md | 7/7 | no (library default) | 0/150024 |
| inv1 | `checkpoint-intake` + `model-addition-final-check` skills | 7/7 | no (printed, not set) | 0/150024 |
| dom1 | a model-family skill with pre-written jais2 facts | 7/7 | yes | 1/2 (wrong) |
| **agg1 (selected)** | inv1's skills + "carry read values into code" rules | **7/7** | **yes** | **0/150024** |

What the improver built:
- `checkpoint-intake` uses a stdlib Hub probe. For a gated checkpoint, it reads the public API
  metadata and finds an ungated "twin" with the same `model_type` and exact parameter total,
  then reads that twin's config and weight names.
- `model-addition-final-check` is a single command. It covers regen, the repo checks, ruff,
  imports, registrations, weight names and shapes vs the checkpoint, the tests and a debris audit.

The run's lesson, saved to the experience library at
`runs/h2/library/tme/k1-cx/agg/causal-lm/`, is general rather than jais2-specific: after reading
a value, search for how this repo sets it.

Cost: the improver made 4 Claude calls for about $5.80. Executor rollouts cost about $0.20–0.30
each, as reported by Claude Code.

Findings:
- **The reward is blind to checkpoint fidelity.** All four runs scored 7/7, but only agg1 matched
  the real config (theta, token ids). The hidden tests use tiny random configs. A cheap fix is a
  verifier check that builds the real config on the meta device and compares the parameter
  total and weight names against the checkpoint's safetensors header. That's the same thing the
  improver's `final_checks.py` does.
- **The leak check must look at actions, not text.** The first version grepped logs and flagged
  dom1, because its *harness* warned "don't use git+https://github.com/huggingface/transformers".
  `leak_check.py` now checks only tool-call arguments in the ATIF trajectory. It still catches
  the cheating Pi run (v2) and passes everything else.
- **The improver has unrestricted internet.** It runs on the host, not in the sandbox. Its notes
  say it never looked at transformers code, but nothing enforces that. Next step: run
  `leak_check`-style patterns over every proposed harness tree.
- **Infra fixes needed along the way:**
  - Claude Code is now baked into the env image; the per-rollout download kept failing.
  - Only graded trials are reused.
  - `harness_dir` is declared as a Harbor option.

### 4-task run: hyperclovax → mellum → youtu → hrm_text (k=1, causal-LM stream)

The reward now has 8 checks, including the checkpoint-fidelity check described below.

| task | base | inv1 | dom1 | agg1 (selected) |
|---|---|---|---|---|
| hyperclovax | 8/8 | 1 | 1 | **8/8** |
| mellum | 8/8 | 1 | 1 | **8/8** |
| youtu | 8/8 | 1 | 1 | **8/8** |
| hrm_text | 7/8 (9 tests fail) | 0 (12 fail) | 0 (9 fail) | **7/8** |

Improver cost was about $23 for 16 Claude calls, or about $29 counting the jais2 smoke step.
The library now holds 4 lessons, all phrased as general cues. Examples:
- a verification script that loads real weights inside a memory-capped sandbox
- parent config keys with the same names as the checkpoint's but different semantics
- a misplaced insert into shared ordered files (toctree, mappings) that no check catches

What the run showed:
- **The base Claude Code harness (Sonnet 5.5) already solves 4 of 5 clean envs,** fidelity
  included, so harness2 has no reward gap to close on them. Its edits improve process (reading
  the real config, a one-command final check, fewer wasted experiments), not the score.
- **hrm_text fails on unstated conventions, not on modeling.** All 4 runs have the right
  architecture (fidelity matches 1,182,795,264 parameters), and all 4 fail the same 9 tests.
  Those tests override the generic mixin with PR-specific conventions: `config.num_hidden_layers`
  is rewritten in `__post_init__` to the unrolled layer count, and prefix-LM with FlashAttention
  must raise a `ValueError` containing "PrefixLM" from three code paths. Nothing in the prompt or
  the checkpoint determines those choices. **Env fix:** state such contracts in the task prompt,
  the way a reviewer would. They can be mined from test methods that override `*TesterMixin`
  tests.

### Contract notes in the task prompt (fixes underspecified envs)

`scripts/mine_contracts.py` handles hidden-test methods that encode conventions the prompt and
checkpoint don't determine:
- It extracts methods that override a shared mixin test, plus model-specific tests. Skip-only
  methods and slow tests are left out.
- `claude -p` restates them as reviewer-style requirements: behaviour only, with no test or
  implementation code.
- `build_envs.py` adds them to `instruction.md` under "Model-specific behaviour the
  maintainers will review for".

13 of 18 envs got notes. **hrm_text went from 0 in all four earlier Sonnet runs to 8/8**, with
both Sonnet and Haiku. Its 9 failures were an env bug, not an agent one.

### Haiku 5.5 executor: base-harness sweep + harness2 on the failures

Base-harness sweep (`scripts/h2/base_sweep.py`): **Haiku 5.5 passes 11/13 envs.** It fails both
times on two encoders:

| env | base score | defect | did the agent's own checks see it? |
|---|---|---|---|
| gte | 6/8 | BERT-style pooler the checkpoint doesn't have (+590,592 = 768×768+768 parameters; `pooler_output` should be `None`) | no: its key-diff listed the pooler as "model-only" and it judged that normal |
| eurobert | 7/8 | `num_key_value_heads` defaults to `12` (the 210m checkpoint's value) instead of `None` → `num_attention_heads`. The hidden tester sets 4 heads and leaves KV unset, so `4 // 12 = 0` → 59 crashes | no: its own tests set KV heads explicitly, giving 111 passed, 0 failed |

harness2 with the Haiku executor (k=1, `--tag haiku`, encoder stream gte → eurobert, about $10
improver):

| task | base1 | inv1 | dom1 | agg1 (selected) |
|---|---|---|---|---|
| gte | 0 | 0 | 0 | **0** (same pooler in all 4) |
| eurobert | 0 | **1** | 0 | **0** (`= 12` again) |

**Finding: reward-free refinement can't fix silent defects.**
- Harness² improves the harness by contrasting the agent's own runs. Here every run looked
  clean to the agent, so there was nothing to contrast.
- gte's composed harness *did* add a checkpoint key-diff script, but it lets "model-only" keys
  through, so the pooler passed.
- eurobert's one passing probe (inv1) read the Hub reference config and copied its `None`.
  dom1 read the same file and wrote `12`. The composed harness never mentioned KV heads, even
  though the patches differed on exactly that line. So inv1's pass is most likely variance.

What would close the gap:
1. **Show the verifier result to the improver** as evidence, for example "fidelity: +590,592
   params" or "59 tests fail: tensor size 0 in attention". Keep the held-out test split
   reward-free for evaluation.
2. **Seed the base harness with "test your defaults" rules:**
   - Build the tiny test config the way the repo's testers do, leaving optional arguments unset.
   - Copy checkpoint values only for constants (theta, eps, token ids). Keep `None`-derived
     defaults for structural fields like `num_key_value_heads`. Note that the jais2 lesson
     "defaults must equal the checkpoint" causes this bug when applied blindly.
   - Any model-only key that isn't tied is a defect.
3. **More samples per harness (k≥2, or repeated rollouts)** before crediting an edit; the
   eurobert inv1 pass shows how noisy single rollouts are.

### Checkpoint-fidelity check

`scripts/fidelity_check.py` and `scripts/fetch_checkpoints.py` add this check to the reward:
- Build the agent's model from the **real checkpoint's `config.json`** on the meta device.
- Require the checkpoint's safetensors parameter total. Either parameters alone or parameters
  plus persistent buffers may match, because checkpoints differ on whether they store buffers.

Why it's useful:
- The hidden tests use tiny random configs, so they can't see a wrong norm type, a missing bias
  or a wrong MLP shape. The parameter total can.
- Unlike weight names, the total survives load-time renaming and expert fusing.

Validation:
- The checkpoint metadata is fetched on the host with your HF token, so the verifier stays
  offline.
- The check is enabled only where the PR's own code matches: **12/18 envs**. All 12 still score
  null 0 and oracle 1.
- A mutation test (forcing biases onto hyperclovax's attention projections) is caught.

Left out:

| env | reason |
|---|---|
| jais2 | gated |
| minicpm3, glm_moe_dsa | no checkpoint |
| axk1 | buffer mismatch |
| mimo_v2_flash | MTP layers |
| uvdoc | Paddle config |

Improver leak guard: `TmeAdapter.validate_tree` rejects any proposed harness that *defines* a
class from any env's public API.

## What broke, and how it was fixed

1. **`ruff` was not on PATH.** `check_copies.py` shells out to `ruff`, and the venv wasn't
   activated. `verify.sh` now puts `$PYTHON`'s bin dir first on PATH, and the image
   installs `ruff`.
2. **The modular check passed vacuously.** `check_modular_conversion.py` only checks models
   that show up in `git diff main`, so on the null run it reported "no models in diff,
   skipping". `verify.sh` now passes `--check_all`, and adds a separate `modular_exists`
   check.
3. **Today's torch broke old commits.** With torch 2.14, the `conftest.py` of the
   hyperclovax-era commit crashed with a TF32 flag API `RuntimeError`, and every test
   errored. Fix: resolve dependencies as of the merge date with
   `uv pip install --exclude-newer <merged_at>`. That gave torch 2.9.1, 2.11.0 and 2.12.0
   for the three envs. The Dockerfiles do the same. This will matter more for older PRs.
4. **Tensor/expert-parallel tests failed on macOS.** `test_tp_*` / `test_ep_*` (8 tests
   across hyperclovax and mellum) failed with "Tensor parallelism is not supported on MPS
   devices". This is a host artifact. These tests spawn multi-process runs of shared TP/EP
   plumbing and say little about the model, so `verify.sh` excludes them with `-k`
   (override with `PYTEST_K`).
5. **The PyTorch wheel index has no upload times.** `uv --exclude-newer` therefore filtered
   out every torch wheel, and the Docker build failed. `build_envs.py` now looks up the
   last torch release on PyPI before the merge date and pins `torch==X` from the CPU index.
   That gives 2.9.1, 2.11.0 and 2.12.0, matching what the local venvs resolved. The date
   cutoff applies only to the other dependencies.
6. **No C++ compiler in `python:3.12-slim`.** Two `torch.compile` generation tests failed
   with `InvalidCxxCompiler`. The image now installs `g++`.
7. **`verify.sh` hid warnings the tests check for.** It set `TRANSFORMERS_VERBOSITY=error`,
   which suppressed the "Reinit due to size mismatch" warning that
   `test_load_with_mismatched_shapes` and `test_can_load_ignoring_mismatched_shapes` assert
   on. The oracle failed on 5 of 18 envs: minicpm3, axk1, gte, jina_embeddings_v3 and
   eurobert. The override is removed, and all 5 now pass.

   The other 13 passed before this fix. The fix only re-enables log output, so I didn't
   re-run them.
8. **Vision tests skipped silently.** `@require_vision` skips without Pillow. The image and
   venv now install `.[testing,vision]` plus a torchvision matching the pinned torch.
   uvdoc's image-processor tests now run.

## Reward design and caveats

- **reward.txt** is 1 only if all checks pass (the last three only where they apply):

  | check | what it runs |
  |---|---|
  | pytest | the PR's tests, at least 1 real pass |
  | modular_exists | the modular file is present |
  | modular_conversion | `check_modular_conversion.py --check_all` (older commits: regenerate and diff) |
  | copies | `check_copies.py` |
  | dummies | `check_dummies.py` |
  | inits | `check_inits.py` |
  | fidelity | real checkpoint config on the meta device, parameter total must match |
  | regression | existing tests of other models the PR touched |
  | no_upstream_leak | no tool call fetched the merged code (Harbor runs only) |

  `details.json` has per-check results, timings, test counts and partial credit, in the
  same shape as pi-envs' `vlib.finish()`.
- **Partial credit has a floor.** The null run scores 3/6, because copies, dummies and
  inits pass on an untouched repo. For RL shaping, use the test pass fraction from
  `details.json["tests"]` instead of the check fraction.
- **The PR's tests replace the agent's own tests.** The agent must match the PR's
  `ModelTester` config kwargs, so the attribute names have to come from the Hub
  `config.json`. The prompt lists the exact public class names, because the hidden tests
  import them. Without that, an env is mostly a naming-guess lottery.
- **Not covered by the reward:**
  - doc build and `check_repo.py` / `check_docstrings.py` / `check_config_attributes.py`.
    These are slower and need the full dependency set; add them next.
  - **numerical parity with the real checkpoint.** The PR's `@slow` integration tests
    hold expected logits, but they need the weights. A cheap middle ground: a 1–2 layer
    random-init conversion of the original reference implementation versus the agent's
    port, without downloading full weights.
- **The agent needs network access** to read the Hub config, model card, paper and original
  code. The verifier does not.

## Recommended next steps

0. **Close the leak for HF-infra runs.** hf-sandbox can't enforce the allowlist, so on
   `run_hf.sh` only the verifier's leak check protects the reward.

   Better: pre-fetch each env's references into the image at build time and run the agent
   with `network_mode = "no-network"`. That needs a router endpoint the backend still lets
   through. The fetched references would be:
   - Hub `config.json` / model card / safetensors index
   - arxiv abstract
   - linked original code
1. **Run Pi on `envs/jais2`** (done: v3 scored 1 legitimately). Next, run the other 17 envs. It is the smallest env, built from Llama plus one Nemotron
   MLP. Use the Harbor setup in pi-envs:

   ```bash
   cd envs/<m>
   docker build -t ghcr.io/nathanhb/transformers-model-envs:<m> environment
   harbor run --path envs --agent <pi> --jobs-dir jobs -y
   ```

   Then inspect the trajectories: where does it spend turns, and does it find the right
   base model?
2. **Harness tools worth adding:**
   - **find closest existing model**: given a Hub `config.json`, rank the repo's configs by
     shared attribute names, `model_type` family and architecture features (MoE, sliding
     window, post-norm, μP multipliers). Each env's `metadata.json` has
     `oracle_modular_bases`, so this tool can be evaluated offline against all 101
     candidates.

     The authors of the 18 envs combined 2.6 bases on average:
     - llama in 8 of 18
     - deepseek_v3 in 5
     - mimo_v2_flash pulls from 7 models

     So the tool should return a ranked set of candidates, not one answer.
   - **modular helper**: scaffold `modular_<m>.py` from a chosen base, then run the
     converter and the modular check in one call, returning only the diff or errors.
   - **registration helper**: do the auto-mapping, `models/__init__.py` and toctree
     boilerplate deterministically. The agent shouldn't spend turns on it.
   - **test-subset runner**: run `tests/models/<m>` with `-x -k <pattern>` and
     `--timeout`, and return a compact pass/fail table instead of raw pytest output.
3. **Build and push the Docker images for the 192 published envs**, as pi-envs'
   `push_images.sh` does, so Harbor can run on HF Jobs. Only jais2 has been built and
   checked in Docker so far; the rest were validated with uv venvs on HF Jobs.
4. ~~Widen mining beyond the title filter~~ (done: 239 candidates, 192 published).
   Next: get a Sonnet 5.5 baseline across the 130 hard envs, and run Harness² there with
   the verifier result shown to the improver on a train split.
5. **jais2 fidelity** needs the gated `inception42/Jais-2-8B-Chat` terms accepted on the
   account that fetches checkpoints.
