# transformers-add-model

Harbor tasks where an agent adds a model architecture to 🤗 transformers from the model's original code,
graded by logprob equivalence with the merged implementation.

```
models/<model>.json   one file per v1 task (27): the PR, the original code (pinned), the tiny config, the repo checks
task-template/        what every task is made of
  instruction.md        prompt template ($placeholders)
  Dockerfile            image: transformers at the PR's parent commit + the original code + its own venv
  task.toml             Harbor config template
  tests/                the verifier, copied unchanged into every task (verify.sh + grade.py + checks)
  tools/                the transformers model debugger, for the agent
build.py              models/<m>.json -> tasks/<m>/, the v1 task (graded on the vendor's checkpoint format, MIC:
                      mic/REPORT.md); also `new`, `validate` and `revise`
fixture-builder/      ./fixture-builder/build.sh <m>: the task's test fixtures (an HF job on the task's image)
mic/                  the MIC design report (REPORT.md), and gpu_smoke.py: check a GPU task image on a real GPU
transformer_models_fixes/  fixes to the merged PRs where they don't reproduce the original (transformer_models_fixes/README.md)
launch.sh             run an agent on the v1 tasks on HF Jobs (Harbor, hf-sandbox), and job status: one script
pi_self_review/       the pi-sr agent: Harbor's pi plus the self-review tools as a pi extension (TOOLING.md)
reviewer-agent/       the review judge: Claude Sonnet reviews a model addition like a transformers maintainer
                      (sonnet_pr: the whole PR, the maintainers' rulebook, the canonical atlas), calibrated on the real
                      PRs' review comments; mic_agents.py reviews agent runs, open_agent_prs.py / post_review.py put them on
                      GitHub PRs (reviewer-agent/README.md). Its data (PR snapshots, past reviews) is not in git:
                      hf buckets sync hf://buckets/SaylorTwift/transformers-add-model-legacy/judge/data reviewer-agent/data
(legacy)              everything not needed to build and run v1 (v1/v2 docs and scripts, the review judge, the
                      lean-port skill and review gate, result pages and explorers, research, non-v1 models, local data)
                      is in the private bucket hf://buckets/SaylorTwift/transformers-add-model-legacy
tasks/  .cache/       generated (gitignored)
```

Adding a new model: follow `ENV_BUILDING.md` (workflow, pitfalls, fixes). Agent tooling: `TOOLING.md`.

## A task

`tasks/<m>/` is a plain Harbor task:

- `environment/`: the Dockerfile and its build context. That's the transformers repo at the PR's
  parent commit (history dropped), the model's original code in `/app/original/<dir>/` with a venv
  in `/opt/original/venv` that can run it, and the debugger in `/opt/tools/`.
- `instruction.md`: the prompt. It covers the original code, the released `config.json`, the
  transformers tenets, how to check against the original, and how the task is graded.
- `tests/`: `verify.sh` writes `reward.txt`: 1 only if every graded check passes. `env.json` holds
  everything model-specific. The graded checks:
  - The modular file exists and generates the modeling files.
  - The `make check-repo` checks the merged PR passes in this tree.
  - `fidelity`: the real `config.json` builds the model through the top-level names, with the
    checkpoint's parameter count.
  - Existing models' tests, where the PR changed shared code.
  - `equivalence`: the reference (the parent commit plus the merged PR) and the agent's model get
    the same random weights on a shrunk config. Log-probabilities must match within 1e-4, padded
    rows included, and greedy generations must match with and without the cache. A debugger trace
    points to the first module that differs.
  - The leak check: the agent must not fetch the merged code.

  `review_checks.py` reports how much maintainer review the code would need (report-only).
- `solution/`: the oracle, which is the merged PR minus its tests.

## Add a model

```bash
python build.py new 42028                 # scaffolds models/<m>.json from the merged PR (commits, model name)
$EDITOR models/<m>.json                   # fill the TODOs (see below)
python build.py <m>                       # -> tasks/<m>/
python build.py validate <m> --python <py>   # no-op must score 0 and the oracle 1
```

Spec fields (`models/minimax_m2.json` is a complete example):

| field | what |
|---|---|
| `model`, `name`, `level` | the model package (`src/transformers/models/<model>/`), display name, difficulty |
| `pr`, `parent`, `merge`, `merged_at` | the merged PR: the task starts at `parent`; the reference is `merge` |
| `torch` | the torch version for the image (last release before `merged_at`) |
| `original` | the code the agent ports. Either `hub` + `revision` (a Hub repo, fetched without weights) or `git` + `commit` (a whole code repo, without history), plus `dir`, `requirements` (its venv: never a transformers that ships the model), `about` (one sentence for the prompt) and optionally `extra`: a folder under `models/` copied next to the original in `/app/original/` (e.g. CPU versions of GPU-only kernels and a runner), never into it |
| `checkpoint` | `model_type`, `architectures`, `classes` and `param_total` of the released checkpoint (the fidelity check) |
| `tiny_config` | the shrunk config `equivalence` builds both models from |
| `repo_checks` | name -> command, for the `make check-repo` checks the merged PR passes in this tree |
| `regression` | existing models' test dirs to run when the PR changed shared code |
| `forbidden` | extra leak patterns (regexes), e.g. Hub repos that ship the merged code |
| `reference_fix` | optional patch (path under `models/`) applied on top of the merged code where it disagrees with the released model |
| `debugger_builtin` | `false` for trees older than transformers' built-in model debugger (2025-03) |

The config.json the agent sees and the fidelity check uses is the original's (`original/<dir>/config.json`), or
`config` (a path under `models/`) when the original's config isn't in transformers' format (e.g. BLT: the
transformers-format config the released checkpoint was converted to).

`validate` needs a Python env with the tree's dependencies, e.g. a venv with transformers installed
editable at the parent commit (torch, ruff, libcst, pytest). The repo under test is passed via `PYTHONPATH`.
The transformers history is a blobless clone in `.cache/transformers`. Point `TRANSFORMERS_REPO` at an
existing clone to reuse it.

## Run on HF infra

```bash
./launch.sh run <job-name> [model ...]      # all 27 tasks by default; AGENT=pi|pi-sr|claude-code, MODEL=..., SKILLS=...
./launch.sh status <job-name>-<flavor> ...  # reward and failure per finished trial
```

Tasks come from the private dataset SaylorTwift/transformers-add-model, images from the Hub container registry
(huggingface.co/containers/SaylorTwift/transformers-add-model-sandbox); one HF job per sandbox flavor (CPU tasks on
cpu-upgrade, GPU tasks on rtx-pro-6000, or the GPU their original needs). `launch.sh` also makes Harbor work with
huggingface_hub >= 2.7, whose dedicated sandboxes run commands unprivileged. To update a task in the dataset:
`hf upload SaylorTwift/transformers-add-model tasks/<m> <m> --repo-type dataset`.

Results land in the bucket at `<job-name>/<trial>/verifier/`: `reward.txt`, `details.json` (each
check, plus the report-only review score), `equivalence.json`, `review.json` and `agent.patch`.

`launch.sh` reads the Claude Code token from `.claude_token` (or `$TOKEN_FILE`). It sends the token
to HF Jobs as an encrypted secret through a temporary file. Never commit it.

## Review quality (report-only)

`reviewer-agent/review_judge.py prompt <agent.patch> <model> --repo <starting-commit tree>` builds an LLM-judge
prompt. The judge lists issues by severity (blocking 4, major 2, nit 0.5), and `score` sums them into a
review load. `reviewer-agent/calibrate_review.py` compares the first reviewed draft and the merged commit of real
PRs.
