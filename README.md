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
./launch.sh SaylorTwift/transformers-add-model [model]     # all 27 tasks on HF Jobs, pi with Kimi-K3.1-Pro by default
```

Harbor clones the tasks from the dataset and runs each in an HF sandbox on its prebuilt image. There is one HF job per
sandbox flavor: the CPU tasks run on `cpu-upgrade`, the GPU tasks on `rtx-pro-6000` (or the GPU their original
needs). Trials, with full agent traces and grader logs, land in the jobs bucket under `<run>-<flavor>/`. The job
uses your HF token for the sandboxes and for the model (through the HF router). The run name is `RUN` (default: the date).

Any Harbor setup can run the dataset too (`harbor run --repo https://huggingface.co/datasets/SaylorTwift/transformers-add-model -p .`):
each task's `task.toml` names its prebuilt image, and `environment/Dockerfile` is the recipe it was built from
(`images.sh`). With the `oracle` agent every task must score 1, with `nop` 0.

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
release (`transformer_models_fixes/`).

## Repo

```
models/<model>.json       one spec per task: the PR, the pinned original code, the tiny config, the repo checks
task-template/            what every task is made of: prompt, Dockerfile, task.toml, tests/ (the grader), tools/
build.py                  python3 build.py [model ...]: models/<m>.json -> tasks/<m>/, exactly the published task
images.sh                 ./images.sh <model ...>: the published task's environment/ -> its image (one kaniko HF job each)
runner/                   the image launch.sh runs Harbor in (Harbor + git-lfs): cr.hf.co/saylortwift/harbor
fixture-builder/          ./fixture-builder/build.sh <model>: the task's test checkpoints (an HF job on its image)
transformer_models_fixes/ fixes to merged PRs that don't reproduce the release
launch.sh                 run an agent on the tasks (HF Jobs + Harbor + hf-sandbox)
pi_self_review/           the pi-sr agent: pi plus self-review tools (agent-guidelines/TOOLING.md)
reviewer-agent/           python3 reviewer-agent/review.py <trial dir>: Claude Sonnet reviews a passing port like a
                          transformers maintainer (review load: blocking 4, major 2, nit 0.5)
```

From the repo to the Hub:

```bash
python3 build.py <model>                                                     # build the task
hf upload SaylorTwift/transformers-add-model tasks/<model> <model> --repo-type dataset   # publish the task
./images.sh <model>                                                          # build and push its image (an HF job)
```

To add a model: write `models/<m>.json` (start from an existing one; `agent-guidelines/ENV_BUILDING.md` walks through it),
build, publish and build its image as above, then run it with Harbor's `oracle` agent (must score 1) and `nop` (must score 0).
