# v2: add a model to transformers, from its original code

**The end goal is a code factory for transformers:** a coding agent that, given "add model X"
and the model's original code, produces a PR that is ready to merge. Building it takes two steps:

1. **The eval suite (this repo, now):** environments and graders built from real past model
   additions, which measure how well a given harness / model combination does the task.
2. **Optimization (later):** use the suite to improve a harness / model combination in a loop:
   evaluate, inspect the trajectories, change the tools, prompt or model, repeat.

v1 built 192 envs graded by the PR's own tests, then 11 "no-tests" envs graded by output
equivalence. Its lessons are in [LEARNINGS.md](LEARNINGS.md). In short:

- The PR's tests are a weak reward.
- Output equivalence works.
- Agents ship a wrong model confidently when they have nothing with a known answer to check
  against. They also ignore prose rules and route around failing checks.

## Goals, in order

1. **The agent can add a model from existing reference code.** It is given the original
   implementation, runnable, and must produce a transformers model that gives the same
   log-probabilities. This is what v2 grades now, with the reference-code levels L2–L4.
2. **Later: it adds the model cleanly, leaving the maintainers almost no review work.** That
   means the right reuse through modular, the library's conventions, and no back-and-forth.
   L0 and L1 serve this phase. They are day-0 additions where the maintainers had very little
   to say, so they show what a PR that needs no review looks like. They had no reference code
   (the vendor wrote the transformers code directly), so they don't fit phase 1 and are
   deferred.

## The levels

| Lvl | Model (`model_type`) | PR | What the agent starts from | Status |
|---|---|---|---|---|
| 0 | Cohere2 (`cohere2`) | [#35224](https://github.com/huggingface/transformers/pull/35224). Day-0; the maintainers had little to say. | Hub repo `CohereLabs/c4ai-command-r7b-12-2024` (config, tokenizer, card). No reference code exists. | deferred to phase 2 |
| 1 | GLM-5 (`glm_moe_dsa`) | Fork `new-model-addition-glm-5` #1 → upstream [#43858](https://github.com/huggingface/transformers/pull/43858) | Hub repo `zai-org/GLM-5` (config, card). No reference code exists. | deferred to phase 2 |
| 2 | MiniMax-M2.5 (`minimax_m2`) | [#42028](https://github.com/huggingface/transformers/pull/42028), 56 review comments | The whole Hub repo `MiniMaxAI/MiniMax-M2.5`, whose remote code is close to transformers | **built.** Kimi K3.1 Pro (Pi): reward 1, logprob diff 0.0, review checks 14/17. Sonnet 4.5's passing runs: review checks 2–7/17 |
| 3 | DeepSeek-V4 (`deepseek_v4`) | [#45643](https://github.com/huggingface/transformers/pull/45643), 123 review comments | The whole Hub repo `deepseek-ai/DeepSeek-V4-Flash` at the release commit `6c858e7` (`inference/` with GPU kernels) | **built.** Kimi K3.1 Pro (Pi): reward 0. Unpadded logprobs match to 6.5e-6, but the left-padded row differs and the `detr` config mapping is broken. Sonnet 4.5: 0 of 3 |
| 4 | BLT (`blt`) | [#38579](https://github.com/huggingface/transformers/pull/38579), 197 review comments | A full clone of `facebookresearch/blt` at `4ae7a62`, the last commit before the merge | todo |

Two candidates were considered and dropped:
- **DeepSeek-V4.1-Flash** (`deepseek_v41`) has no transformers implementation to grade against.
- **`new-model-addition-glm-5` #47** turned out to be GLM-Image-2, not GLM-5.

L0 and L1 are kept as the reference points for phase 2. What phase 2 grades, i.e. how close the
agent's PR is to one that needs no review, is not designed yet.

## Design decisions

- **Verification is the most important step.** A model that works can only be added with runtime
  verification: running it and checking its outputs against the original. Reading the code or
  passing static checks is not enough. Both the agent's workflow and the grader are built around
  this.
- **Start from the PR's real parent commit.** Starting from today's main with the model removed
  was rejected: PRs also change shared code (cache, masking, conversion mapping, generation),
  and that is part of the task.
- **Ship the original whole, never a single file.** That means the full Hub repo (without
  weights) or the full code repo, in `/app/original/<name>/`. It gets its own venv,
  `/opt/original/venv`, with the library versions it was written for. For example, the M2.5
  remote code needs transformers 4.57.1, while the repo under test is 5.0-dev. So the agent can
  run both models side by side.
- **Grade by logprob equivalence, not tests.** Maintainers' tests are not used at all. The agent
  writes its own tests, but they aren't run or reported.
- **Compare module by module with the debugger.** The agent is told to use transformers'
  `model_addition_debugger_context` (or `model(..., debug_io=True)`) to find where its model
  first differs. The grader uses the same debugger to report the first divergent module.
- **Base the prompt on the [transformers tenets](https://huggingface.co/spaces/transformers-community/Transformers-tenets).**
  It covers source of truth, one model one file, modular, standardize-don't-abstract,
  consistent public surface and minimal user API. Each rule the prompt states is backed by a
  graded check.
- **No model integration contracts (MIC) for now.** tmic is coupled to recent transformers
  internals: it crashes on the 2026-01 MiniMax tree and can't run on the 2024/2025 trees. A
  version-independent runner (`scripts/v2/mic.py`) exists, but it is not used yet.

## Env layout (`envs_v2/<model>/`)

```
instruction.md               prompt
task.toml                    Harbor config: agent 4h, verifier 1h, 4 CPU / 8 GB, tags v2 + level-N
metadata.json                PR, parent/merge commits, level, original source
environment/
  Dockerfile                 v1 image (repo at the parent commit + deps), plus:
                               COPY original/ → /app/original/
                               /opt/original/venv (the original's requirements)
                               COPY tools/ → /opt/tools/
  original/<name>/           the whole original repo, no weights
  tools/model_debugging_utils.py   standalone copy of the debugger, for trees that predate it
solution/
  oracle.patch, solve.sh     the PR minus its tests (+ reference_fix.patch where needed)
tests/                       hidden from the agent
  test.sh → verify.sh        writes reward.txt + details.json
  grade/grade.py             logprob equivalence + debugger trace diff
  grade/equivalence.py       v1 weight matching
  grade/model_debugging_utils.py
  grade/tiny_config.json     shrunk config (same structure, tiny sizes)
  reference.patch            the merged code, to build the reference
  checkpoint/                real config.json + parameter total, fidelity_check.py
  repo_checks.txt            the `make check-repo` commands the oracle passes in this tree
  leak_check.py, forbidden.txt, allowed_installs.txt
  modular.txt, regression.txt, own_utils.txt
```

`scripts/v2/build_envs.py <model>` builds an env from three sources:
- the v1 base env (`envs/<model>`)
- `data/v2/models.json` (level, Hub repo and revision, how to run the original, tiny config)
- `data/v2/<model>/` (the `original/` snapshot and `repo_checks.txt`)

## The prompt

`instruction.md`, generated by `scripts/v2/build_envs.py`, has these sections:

- **Task.** Add `<model>` to `/app/transformers`, naming the class users load and the `model_type`.
- **What you start from.** Where the original lives and how to run it, and that it is the
  specification ("where it and what you remember about similar models disagree, the original
  wins"). The full released `config.json` is included.
- **How transformers code is written.** The tenets, condensed.
- **Requirements.**
  - A modular file, then generate the modeling/configuration files from it.
  - Registration, with an existing model's `__init__.py` as the pattern.
  - A doc page.
  - `AutoConfig.for_model(model_type, **config.json)` and building the model on `meta` must work.
  - Changes to shared code must be backward compatible.
  - Tests of its own.
  - `make check-repo`, but not a blind `make fix-repo`, which rewrote other models in v1.
- **Check it against the original.**
  - Load the same random weights into both models.
  - Compare logprobs on a batch, a left-padded batch and greedy generation with and without the
    cache. They should agree to about 1e-5.
  - When they differ, trace both with the debugger and diff module by module.
  - Never simplify or stub a component to get past an error.
- **Before you finish.**
  - Time is not a constraint.
  - Import the model from top-level `transformers` in a fresh process, not through submodules
    or `sys.path`.
  - Report honestly.
- **Rules and grading.** No fetching an existing transformers implementation, and a description
  of how it is graded.

## The grader (`tests/verify.sh`)

### Run order

1. The agent's work is saved as `agent.patch`: a diff against the parent commit.
2. `utils/` and `pyproject.toml` are restored to the parent commit's versions, except files the PR
   itself changed (`own_utils.txt`). Editing a check or the ruff config doesn't help.
3. The graded checks run in `/app/transformers`. All must pass for reward 1:

| Check | What it verifies |
|---|---|
| `modular_exists`, `modular_conversion` | the modular file exists, and the generated files match it |
| `make check-repo` subset (`repo_checks.txt`) | for MiniMax: ruff check and format, sort_auto_mappings, doc_toc, copies, dummies, modeling_structure, inits, pipeline_typing, config_docstrings, config_attributes, doctest_list, update_metadata, add_dates |
| `fidelity` | the real `config.json`, unchanged, goes through `AutoConfig.for_model` and the **top-level** class in a fresh process, builds on `meta`, and has the checkpoint's parameter total |
| `regression` | existing models' tests, where the PR changed shared code |
| `equivalence` | logprob equivalence with the reference (below) |
| `no_upstream_leak` | the leak check on the agent's tool calls (below) |

### Equivalence (`grade.py`)

The grader builds two copies of transformers:
- **Reference:** a fresh git worktree of the parent commit, plus `reference.patch` (and a fix
  patch where the merged code disagrees with the released code).
- **Model under test:** `/app/transformers`, the agent's work.

**Step A, in the reference** (`grade.py ref`):
- Build the model from `tiny_config.json`, through `AutoConfig.for_model` and the top-level class.
- Give every weight a seeded random value. Norms get 1 + noise, so a missing term can't hide.
- Record logits on 2×300 random tokens, and on the same batch with row 1 left-padded by 37
  tokens.
- Record greedy generation of 20 tokens from a 40-token prompt, with and without the cache.
- Record a debugger trace of one forward pass.

**Step B, on the agent's model** (`grade.py check`):
1. Build it the same way.
2. Map the reference's weights onto it. The mapping goes by name pattern, then by shape. It
   handles split/fused tensors and per-expert vs fused experts in either direction. Ambiguous
   choices are resolved by whichever gives the closest logprobs. Internal names and layout are
   the agent's choice.
3. Compare:
   - logprobs on the full batch, max abs < 1e-4
   - the padded batch: row 0 fully, row 1 on its real positions, < 1e-4
   - cached generation must equal the reference's cached or uncached tokens, in case the
     reference's own cache is buggy
   - uncached generation must equal the reference's uncached tokens
4. Trace the same forward with the debugger, pair modules by path (or by name, layer and shape),
   and report the first module that differs by more than 1e-3. This is informational.

`equivalence.json` holds:
- the logprob diffs and argmax agreement
- the generation results
- the weight mapping: renamed, unfilled and unused weights
- `first_divergence`
- the full traceback on a crash

**Validation for MiniMax:**
- **Oracle:** diff exactly 0.0, with all 39 modules matching.
- **M2.5 remote code** (an independent implementation, run on transformers 4.57.1): passes,
  max diff 4e-6.
- **A copy with the attention scaling changed:** fails at 3.3, and the first divergence points at
  `layers.0.self_attn.o_proj`.

### Leak check

The check looks at the agent's tool calls. Each of these fetches the merged implementation and
scores 0:
- GitHub or the GitHub API for `huggingface/transformers`
- PyPI files
- `pip download transformers`
- **installing** any `transformers` from PyPI or git, except the pins in `allowed_installs.txt`,
  i.e. the original venv's own version
- the transformers docs page of the model
- the merge commit's sha
- the per-env patterns in `forbidden.txt`

### Review quality (report-only, phase 2)

It doesn't change the reward. It measures how much review work the PR would still need, in two parts:

- **Mechanical checks** (`review_checks.py`, run by `verify.sh`, written to `review.json` and
  summarized in `details.json`). The agent's tree and the reference tree are probed the same way,
  and each check compares the two, so it follows the conventions of the tree the env starts from.
  - The modular file is at most 1.5x the merged PR's size, and its classes inherit like the PR's do.
  - No class or function is written out when an existing one is at least 80% the same.
  - Experts are laid out like the reference's, with `conversion_mapping` where the PR uses it, and
    the released checkpoint's weight names fill every weight.
  - Config defaults are the release's values. No declared field goes unread, and there are no extra
    config-gated branches.
  - `rope_parameters`, the parallel plans and `_tied_weights_keys` follow the tree's current form.
  - No extra public classes, BC shims, banner comments or nested imports.
  - The shared-code changes the PR needed are present.

  Validated on minimax_m2: the oracle scores 17/17, the no-op 0, and the Sonnet 4.5 run 2/17. That
  run's failures match the maintainers' comments on #42028.
- **Judge checklist** (`data/v2/review_rubric.json`): 16 yes/no items for what the mechanical
  checks can't see, such as the choice of parent class, the attention interface, honest docs and
  scope. `scripts/v2/review_judge.py prompt` builds the prompt from the diff and the mechanical
  findings, and `score` combines the answer with them. The judge runs offline, outside the sandbox.
  It is not yet calibrated (step 2: first-draft vs merged commits of real PRs).

## Running it

- **Images:** private Docker Spaces `SaylorTwift/tme2-<model>`, created with
  `ENVS=envs_v2 PREFIX=tme2 python scripts/hf_spaces.py create <model>`, which uploads
  `environment/` as the build context.
- **Tasks:** staged in the bucket at `tasks_v2/<model>/`, without `environment/original` and
  `tools`, since those are in the image.
- **Job script:** `hf_harbor_v2_job.sh` in the bucket. It stages the tasks, points them at the
  `tme2-` images and runs Claude Code on `hf-sandbox`, with a 4h agent timeout and a 5h sandbox
  idle timeout.
- **Launch:** you run this yourself, since it sends your Claude token as a job secret:

  ```bash
  MODEL=anthropic/claude-sonnet-4-5-20250929 CONC=1 JOBSCRIPT=hf_harbor_v2_job.sh \
    bash scripts/hf_launch_agent.sh <job-name> minimax_m2
  ```

- **Results:** in the bucket `SaylorTwift/transformers-model-envs-jobs` at `<job-name>/`, in the
  `verifier/` folder of each trial: `reward.txt`, `details.json`, `equivalence.json`,
  `agent.patch` and the debugger trace trees.

Local validation, without Docker, on a git worktree and venv at the parent commit: run
`tests/verify.sh` with `REPO=<worktree> PYTHON=<venv python> PARENT=<sha>` on the untouched tree
(must score 0) and with `solution/oracle.patch` applied (must score 1).

## Harness ideas (for step 2, optimization)

Ideas to try on the harness once the suite can measure them:

- **Linters the agent must pass:**
  - **No comments allowed** in the code it writes.
  - **No Markdown files allowed**: no summaries, notes or reports added to the repo.
- **A code / review loop with 2 agents:** one agent writes the code, a second reviews it, and
  they iterate until the reviewer is satisfied. If the coding agent did not run the model as a
  check, the reviewer rejects the PR right away, before reviewing anything else.

## Open items

- **Running a model from the transformers CLI.** Find the easiest way to use the `transformers`
  CLI to run a model, loading checkpoints and so on, so that the model the agent added can
  actually be run. This supports runtime verification (see Design decisions).

- **Phase 1: L3 and L4 still to build.**
  - L3: CPU fallbacks for DeepSeek's tilelang kernels and a runner for a tiny config.
  - L4: run BLT on CPU, and a refcheck against the reference.
- **Phase 2 (later):** grade how clean the PR is, using L0/L1 as the examples of a PR that needed
  no review. L0's 2024 tree will also need the debugger copy and its own set of repo checks.
- **Image oracle run:** `from transformers import *`, `check_repo` and `check_docstrings` failed
  locally only because the vision deps were missing. An oracle run in the image will decide
  whether to grade them.
- **Trace viewer:** the live trace viewer (`SaylorTwift/transformers-model-envs-traces`) only
  lists no-tests runs. It needs a v2 view showing the logprob diff and the first divergent module.
- **Trials and retries:** 3 trials per env, plus retries on infra errors (RemoteProtocolError
  killed 5 of 11 trials in v1's last run).
