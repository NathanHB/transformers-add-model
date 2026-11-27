---
pretty_name: transformers-model-envs
license: apache-2.0
tags:
  - harbor
  - rl-environment
  - agents
  - coding
  - transformers
configs:
  - config_name: default
    data_files: index.jsonl
  - config_name: paper
    data_files: index_paper.jsonl
---

# transformers-model-envs

{n} RL / agent-harness environments for one recurring task: **add a new model architecture to
[`huggingface/transformers`](https://github.com/huggingface/transformers)**. Each environment is
mined from a real merged PR that added a model. The PRs span {first} to {last}: every model
addition since modular files were introduced.

Each environment is set up like this:
- The agent gets the repo at the PR's **parent commit**.
- It gets a short task: the model(s) to add, the public class names, and what the contributor had
  to work from (Hub checkpoint, paper, reference code).
- It's graded with the **PR's own tests** plus repository checks.

The envs are [Harbor](https://github.com/laude-institute/harbor) tasks.

| | count |
|---|---|
| envs | {n} |
| **hard**: the PR also changed shared library code or other models, or added several models | {hard} |
| **clean**: one new model plus the usual registrations | {clean} |
| with a checkpoint-fidelity check | {fidelity} |
| with a regression check (existing tests of other models the PR touched) | {regression} |
| with contract notes in the prompt | {contracts} |
| with a few tests or checks excluded because the merged PR itself fails them | {repaired} |

## Paper variant (`tasks_paper/`, config `paper`)

The setting this variant trains for: a new model, its paper, and tests the maintainers wrote in
advance. It covers the envs that have a paper.
- **The tests are given.** The PR's tests are in the repo from the start and the prompt lists
  them as the spec. They pin the public API and conventions, so there's no API list and no
  contract notes. The grader still restores the original versions before running them.
- **The paper is the only reference.** The model's Hub checkpoints are off limits: they would
  give away the config, weight names and often reference code. `tests/forbidden.txt` lists
  them for the leak check.
- **A held-out check** the visible tests can't be fitted to: where a real config exists, the
  model built from it must have the right parameter total. That's the checkpoint's total, or,
  where its safetensors don't match the merged code (e.g. quantization scales), the merged
  implementation's own total.

On `hf-sandbox`, drop `environment/Dockerfile` from the task so Harbor unpacks `environment/`
(the given tests) into `/app/transformers`. The image is the same as the base env's. Local Docker
builds `COPY` them instead.

## Layout

```
tasks/<env>/
  instruction.md            the task prompt
  task.toml                 Harbor config: CPU only, 4 cpus / 8 GB, agent-phase network allowlist
  metadata.json             PR, commits, references, public API, oracle stats (not shown to the agent)
  environment/Dockerfile    python 3.12 + transformers at the parent commit (no future git history),
                            deps pinned to the merge date, Claude Code pre-installed
  solution/solve.sh         oracle: `git apply oracle.patch` (the merged PR minus its tests)
  tests/test.sh             Harbor verifier entrypoint -> verify.sh
  tests/verify.sh           the reward: writes /logs/verifier/reward.txt and details.json
  tests/hidden/             the PR's tests, mirroring repo paths
  tests/targets.txt         what pytest grades: the new models' test dirs, plus test methods the PR
                            added in shared test modules
  tests/regression.txt      existing test suites of other models the PR touched
  tests/deselect.txt        tests excluded from the reward, with the reason in the source data
  tests/skip_checks.txt     repo checks the merged PR itself fails (disabled for this env only)
  tests/checkpoint/         (some envs) real checkpoint config + parameter total for the fidelity check
  tests/leak_check.py       flags agent actions that fetch the merged implementation
index.jsonl                 one row per env, with its tier and validation record (dataset viewer)
```

## Reward (`tests/verify.sh`)

reward = 1 only if every check passes. `details.json` has per-check results, test counts and
timings.

| check | what it does |
|---|---|
| `pytest` | The PR's tests for the new model(s) **replace the agent's**, run with `-m "not slow"` on CPU. At least one real pass is required. |
| `modular_exists`, `modular_conversion` | The modular file exists and regenerates the modeling files exactly. |
| `copies`, `dummies`, `inits` | Repository consistency checks. |
| `fidelity` | Builds the agent's model from the **real checkpoint's config** on the meta device and requires the checkpoint's parameter total. It catches wrong norms, biases or MLP shapes that tiny random test configs can't. |
| `regression` | Existing tests of other models the PR touched must still pass, so shared-code changes stay backward compatible. |
| `no_upstream_leak` | The merged code is public, so any tool call that fetches it (from GitHub, PyPI, docs, or by naming the merge commit) scores 0. Only actions count, not text the agent read. Runs under Harbor only. |

What's excluded from the reward:
- Tensor-, expert-parallel and FSDP tests (multi-process parallelism plumbing, not the model).
- Timing benchmarks.

How the grading environment is set up:
- Math libraries run one thread per pytest worker, which avoids CPU oversubscription in
  containers.
- Grading can reach the Hub: processor tests download small tokenizer files. It runs after the
  agent has finished, so this can't leak anything to the agent.

Before grading starts, the verifier saves the agent's work as `/logs/verifier/agent.patch`. That's
useful as a deliverable for harness optimisation, for example with Harness².

## Contract notes

Some PRs' tests pin conventions the prompt and checkpoint don't determine. Examples:
- a config that rewrites `num_hidden_layers` in `__post_init__`;
- an error that must contain a specific word.

These conventions are mined from the tests the PR added or changed, and restated in the prompt as
reviewer requirements, with no test or implementation code. Without them, those tests would grade
guesses rather than skill.

## Validation

Every env scores 0 with no changes and 1 with the oracle, regression check included.

Some tests or repo checks fail on the merged commit itself. Typical reasons:
- the main branch was briefly broken;
- the Hub's chat templates changed after the merge;
- generated files had drifted.

Those can't be a fair reward. Up to 5 such tests per env are excluded automatically, and failing
repo checks are disabled for that env only. Envs that need more repair than that were dropped.

## Running

```bash
docker build -t ghcr.io/nathanhb/transformers-model-envs:<env> tasks/<env>/environment
harbor run --path tasks -i <env> --agent oracle -k 1 --jobs-dir jobs -y          # should score 1
harbor run --path tasks -i <env> --agent claude-code -m anthropic/claude-sonnet-5-5 \
  --ak disable_web_search=true --ae CLAUDE_CODE_OAUTH_TOKEN=... -k 1 --jobs-dir jobs -y
```

During the agent phase, network access is limited to the Hub, arxiv and the Anthropic API.
That restriction needs a Harbor environment with egress control, such as local Docker. On
backends without it, such as `hf-sandbox`, only the leak check protects the reward.
`disable_web_search` matters for Claude Code, because WebSearch runs server-side and would
bypass the allowlist.

## Baselines (plain harness, one rollout each)

| executor | result |
|---|---|
| Claude Sonnet 5.5 | **Clean envs:** passes all 5 tried (jais2, hyperclovax, mellum, youtu, hrm_text). **Hard envs:** passes only qwen3_5. Fails deepseek_v32 (it skipped the compile test instead of adding the compile-friendly cache the PR adds), deepseek_v4, kimi_k25, qwen4_exp and deepseek_ocr2. |
| Claude Haiku 5.5 | Passes 11/13 clean envs. Fails **gte**: adds a BERT pooler the checkpoint lacks, caught by `fidelity`. Fails **eurobert**: `num_key_value_heads` defaults to 12 instead of `None`, so 59 tests crash. |
