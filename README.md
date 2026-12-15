# transformers-add-model

A benchmark where a coding agent adds a real model to 🤗 transformers. The agent starts from the commit the model's PR
was opened against and from the vendor's original code. The vendor's released checkpoint has to load through the
agent's port and match the original model's outputs.

27 tasks, each one a model actually added to transformers (DeepSeek-V2/V3/V3.2/V4, GLM, MiniMax, Nemotron-H, xLSTM, ...).

| | |
|---|---|
| Tasks (Harbor format) | [datasets/SaylorTwift/transformers-add-model](https://huggingface.co/datasets/SaylorTwift/transformers-add-model) |
| Sandbox images | [containers/SaylorTwift/transformers-add-model-sandbox](https://huggingface.co/containers/SaylorTwift/transformers-add-model-sandbox), one tag per task (`<model>`, or `<model>-gpu`) |
| Builder, grader, runner, reviewer | this repo |

## Run it

```bash
./launch.sh run my-run          # all 27 tasks on HF Jobs, Kimi-K3.1-Pro with the pi agent; ./launch.sh status my-run-<flavor>
```

It takes the tasks from the dataset and the images from the registry, and starts one HF job per sandbox flavor.
The CPU tasks run on `cpu-upgrade`, the GPU tasks on `rtx-pro-6000` (or the GPU their original needs). Trials,
with full agent traces and grader logs, land in the jobs bucket under `my-run[-<flavor>]/`.

Options are environment variables (header of `launch.sh`):
- `AGENT`: `pi` (default), `pi-sr`, `claude-code`, `oracle` or `nop`.
- `MODEL`: the model to run.
- `SKILLS`: Agent Skills to install.
- `ATTEMPTS`: trials per task.

`AGENT=oracle` must score 27/27 and `AGENT=nop` 0/27. Any Harbor setup can run the dataset too: each task's
`task.toml` names its prebuilt image, and `environment/Dockerfile` is the recipe it was built from (`images.sh`).

## How a task is graded

`tests/verify.sh` writes reward 1 only if every check passes:

- **Release checkpoint (MIC):** a shrunk checkpoint in the vendor's own release format loads through the agent's
  conversion and modeling code. Its log-probs and greedy generations match the merged implementation's.
- **Fidelity:** the full-size release config, converted the agent's way, builds a model with the checkpoint's
  parameter count.
- **Repo checks:** the modular file generates the modeling files, and the `make check-repo` checks the merged PR
  passes still pass.
- **Regressions:** existing models' tests, where the PR touched shared code.
- **Leak check:** the agent must not fetch the merged code.

`solution/` holds the oracle: the merged PR minus its tests, plus a fix where the merged code doesn't reproduce the
release (`transformer_models_fixes/`). The design is in `mic/REPORT.md`.

## Repo

```
models/<model>.json       one spec per task: the PR, the pinned original code, the tiny config, the repo checks
task-template/            what every task is made of: prompt, Dockerfile, task.toml, tests/ (the grader), tools/
build.py                  python3 build.py [model ...]: models/<m>.json -> tasks/<m>/, exactly the published task
images.sh                 ./images.sh <model ...>: tasks/<m>/environment -> the task's image in the registry
fixture-builder/          ./fixture-builder/build.sh <model>: the task's test checkpoints (an HF job on its image)
transformer_models_fixes/ fixes to merged PRs that don't reproduce the release
launch.sh                 run an agent on the tasks (HF Jobs + Harbor + hf-sandbox), and check on runs
pi_self_review/           the pi-sr agent: pi plus self-review tools (TOOLING.md)
reviewer-agent/           python3 reviewer-agent/review.py <trial dir>: Claude Sonnet reviews a passing port like a
                          transformers maintainer (review load: blocking 4, major 2, nit 0.5)
mic/                      design report, GPU image smoke test
```

From the repo to the Hub:

```bash
python3 build.py <model>                                                     # build the task
./images.sh <model>                                                          # build and push its image
hf upload SaylorTwift/transformers-add-model tasks/<model> <model> --repo-type dataset   # publish the task
```

To add a model: `python3 build.py new <pr-number>` scaffolds `models/<m>.json`. Then follow `ENV_BUILDING.md`, and
`python3 build.py validate <m> --python <py>` checks that the no-op scores 0 and the oracle 1.
