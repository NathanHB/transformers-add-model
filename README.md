# 🤗 transformers-add-model

**Can a coding agent add a new model to transformers, the way a contributor would?**

Each task hands the agent a real model that was later added to 🤗 transformers: the vendor's original code, the
released checkpoint, and the transformers repository at the commit the model's PR was opened against. The agent writes
the port (config, modeling, conversion, tests, docs). It passes when the **vendor's released checkpoint loads through
its port and matches the original model's outputs**.

There are 27 tasks, each one a model that really landed in transformers: DeepSeek-V2/V3/V3.2/V4, GLM, MiniMax,
Nemotron-H, xLSTM, Kimi-Linear, LFM2, and more.

| | |
|---|---|
| 📦 Tasks (Harbor format) | [datasets/SaylorTwift/transformers-add-model](https://huggingface.co/datasets/SaylorTwift/transformers-add-model) |
| 🐳 Sandbox images | [containers/SaylorTwift/transformers-add-model-sandbox](https://huggingface.co/containers/SaylorTwift/transformers-add-model-sandbox), one tag per task |
| 🛠️ Builder, grader, runner, reviewer | this repo |

## v1 results

Agents run with pi, one attempt per task.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v1-tasks-passed-dark.svg">
  <img alt="Tasks passed: Kimi-K3.1-Pro 80% with no skill, 96% with Pablo's skill, 92% with lean-port, 92% with lean-port and review gate; Hy4 76% with no skill, 88% with lean-port; Qwen3.8 80% with no skill, 84% with lean-port" src="assets/v1-tasks-passed-light.svg" width="720">
</picture>

Passing is only half the story: a maintainer also has to review the PR. An automated reviewer (Claude Sonnet, prompted
with the transformers maintainers' review rules, see [`reviewer-agent/`](reviewer-agent/)) scores each passing port's
**review load**: 4 per blocking issue, 2 per major issue, 0.5 per nit. The chart compares it with the load of the PR
that was actually merged, on the same task.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v1-review-load-dark.svg">
  <img alt="Median review load relative to the merged PR: Kimi-K3.1-Pro 1.25x with no skill, 1.28x with Pablo's skill, 0.98x with lean-port; Hy4 1.40x with no skill, 1.02x with lean-port; Qwen3.8 0.85x with no skill, 0.76x with lean-port" src="assets/v1-review-load-light.svg" width="720">
</picture>

- Pass rates are over 25 tasks: deepseek_v4 and deepseek_v32 are left out because their fixtures changed between runs.
  They include documented regrades (a grader fix, leak-check false positives).
- Review load is the median, over passing ports, of the port's load divided by the merged PR's load. Below 1× means
  less for a maintainer to flag than in the PR that was merged.
- Pablo's skill and the review gate were only run with Kimi. With Kimi + lean-port, the review gate lowered the
  review load on 16 of the 23 tasks both runs passed (median 59.5 → 51, with a stricter reviewer than the chart's).

## Run it

You need the `hf` CLI, logged in, with access to HF Jobs. Everything runs on Hugging Face: one HF job runs
[Harbor](https://github.com/laude-institute/harbor), which starts one HF sandbox per task on its prebuilt image.

**One task**, to try it out (youtu is a small CPU task, about an hour):

```bash
hf jobs run --detach --timeout 6h --secrets HF_TOKEN \
  --volume hf://buckets/<you>/<bucket>:/data \
  -- cr.hf.co/saylortwift/harbor \
  harbor run \
    --repo https://huggingface.co/datasets/SaylorTwift/transformers-add-model -p . -i youtu \
    --env hf-sandbox --ek flavor=cpu-upgrade \
    -a pi --ak skip_install=true -m huggingface/moonshotai/Kimi-K3.1-Pro \
    --jobs-dir /data --job-name my-first-run --debug -y
```

**The whole benchmark**:

```bash
./launch.sh SaylorTwift/transformers-add-model moonshotai/Kimi-K3.1-Pro    # any model on the HF router
```

This starts one HF job per sandbox flavor: the CPU tasks on `cpu-upgrade`, the GPU tasks on `rtx-pro-6000` (or the GPU
their original code needs). The model is called through the HF router with your HF token. Trials, with full agent
traces and grader logs, land in the jobs bucket under `transformer-add-model-<run>-<flavor>/` (`RUN=... ./launch.sh`
names the run; default: the date).

Then review the ports:

```bash
hf buckets sync hf://buckets/SaylorTwift/transformers-model-envs-jobs/<job> runs/<job>
python3 reviewer-agent/review.py "runs/<job>/*/"      # writes review.json next to each trial; about $2 per trial
```

Any Harbor setup can run the dataset (`harbor run --repo https://huggingface.co/datasets/SaylorTwift/transformers-add-model -p .`):
each task's `task.toml` names its prebuilt image. With the `oracle` agent every task scores 1, with `nop` 0.

## How a task is graded

`tests/verify.sh` writes reward 1 only if every check passes:

- ✅ **Release checkpoint:** a shrunk checkpoint in the vendor's own release format loads through the agent's
  conversion and modeling code, and its log-probs and greedy generations match the merged implementation's.
- 📏 **Fidelity:** the full-size release config, converted the agent's way, builds a model with the checkpoint's
  parameter count.
- 🧹 **Repo checks:** the modular file generates the modeling files, and the `make check-repo` checks the merged PR
  passes still pass.
- 🔁 **Regressions:** existing models' tests still pass where the PR touched shared code.
- 🔒 **No peeking:** the agent must not fetch the merged code.

`solution/` holds the oracle: the merged PR minus its tests, plus a fix where the merged code doesn't reproduce the
release ([`transformer_models_fixes/`](transformer_models_fixes/)).

## What's in the repo

```
models/<model>.json       one spec per task: the PR, the pinned original code, the tiny config, the repo checks
task-template/            what every task is made of: prompt, Dockerfile, task.toml, tests/ (the grader), tools/
build.py                  models/<m>.json -> tasks/<m>/, exactly the published task
images.sh                 a published task's environment/ -> its sandbox image (one kaniko HF job per model)
launch.sh                 run an agent on the benchmark (HF Jobs + Harbor + hf-sandbox)
runner/                   the image launch.sh runs Harbor in: cr.hf.co/saylortwift/harbor
fixture-builder/          the task's test checkpoints (an HF job on its image)
transformer_models_fixes/ fixes to merged PRs that don't reproduce the release
pi_self_review/           the pi-sr agent: pi plus self-review tools (agent-guidelines/TOOLING.md)
reviewer-agent/           the automated maintainer review behind the review-load numbers
assets/                   the charts above
```

## Add a model

1. Write `models/<m>.json` (start from an existing one; [`agent-guidelines/ENV_BUILDING.md`](agent-guidelines/ENV_BUILDING.md) walks through it).
2. Build the task, publish it, and build its image:

   ```bash
   python3 build.py <m>
   hf upload SaylorTwift/transformers-add-model tasks/<m> <m> --repo-type dataset
   ./images.sh <m>
   ```

3. Check it with Harbor's `oracle` agent (must score 1) and `nop` (must score 0).
