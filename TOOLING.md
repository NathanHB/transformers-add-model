# Self-review tooling for the agent

**Goal:** an agent that adds a model to transformers correctly *and* cleanly enough to need almost no maintainer
review. The grader handles correctness (logprob equivalence, repo checks, regressions). This file tracks the
tools the agent uses to check and improve the *quality* of its submission before it finishes. These tools are
not part of the reward.

Status: design agreed 2026-11-24; building tools 1–3 first.

## Why: what reviews ask for most

Data from 2026-11-24: 31 judge reviews of agent patches (Kimi K3.1 Pro and Sonnet on MiniMax-M2 and DeepSeek-V4,
judged by Claude Opus 5.5 and Kimi K3), 57 judge reviews of human PRs (calibration drafts and merges, PR #50905),
and 414 real maintainer comments on 9 PRs (`transformers-model-envs/data/v2/calibration/*/comments.json`).
Load weighs issues by severity: blocking 4, major 2, nit 0.5.

| rubric item | agent: % of reviews | agent: load | human: % | human: load | what it is |
|---|---|---|---|---|---|
| parent_choice | 68% | **116.5** (20 blocking) | 63% | **152.5** | re-implements an existing block; wrong parent |
| config_canonical | **90%** | 101.5 | 60% | 119.0 | non-standard config fields, original-repo aliases, hand-built RoPE fields |
| tests | **90%** | 88.0 | 60% | 104.5 | common tests skipped, custom tester, no real integration test |
| released_paths_only | **81%** | 79.0 | 44% | 76.5 | flags/branches no release uses; modules built but never run |
| delta_only | 84% | 67.5 | 68% | 126.5 | a parent's whole method copied to change one line |
| weights_loading | 58% | 68.5 (12 blocking) | 23% | 22.5 | layout bent to checkpoint names; custom converters in shared code |
| moe_standard | **74%** | 68.0 | 12% | 13.0 | per-expert ModuleList loop instead of fused experts; bespoke router |
| scope | 77% | 60.0 | 44% | 55.5 | unrelated edits, other models changed |
| shared_code_generic | **68%** | 54.0 | 16% | 39.0 | model-specific branches/hacks in shared code |
| attention_interface | **48%** | 46.0 | 12% | 19.0 | hand-rolled attention/masks instead of `ALL_ATTENTION_FUNCTIONS` / `masking_utils` |
| comments_docs_honest | **97%** | 41.5 (nits) | 58% | 55.0 | invented checkpoints in docstrings, "for BC", narrating the reference |

The maintainer comments agree: the top themes are config (11% of comments, in all 9 PRs), removing dead or
unused code (11%), inheriting or reusing (10%), and the standard API for attention, masks, cache and kwargs
(8%, in 8 of 9 PRs). The mechanical `review_checks.py` failures in every agent run: `modular_size`,
`config_branches`, `shared_code_changes`.

Two lessons from the review loops:
- **Reviews drive quality up:** MiniMax went from a review load of 40.5 to 2.5 over 5 rounds.
- **Reviews can also drive scope creep:** DeepSeek rounds 3, 4 and 6 refactored 15–42 other models to add
  hooks a review had named. The tools must keep reuse from turning into editing other models.

## Principles

1. **No reference needed.** The agent never sees the merged PR. Every check runs on the agent's tree, the
   starting commit (`git diff` against it) and the released `config.json`, inside the sandbox, offline, on CPU,
   in seconds to a few minutes.
2. **Facts, not opinions.** Each finding is concrete and located (`file:line`), and says what to do
   ("inherit `X`, override only `forward`: diff below"). No scores, so there's nothing to optimize except
   fixing the finding.
3. **Separate from the reward.** The grader never imports these tools. They may later feed the judge as
   evidence (findings attached to `parent_choice` / `delta_only` claims) and report-only verifier checks, but
   they never become the reward on their own. A tool the agent can run must never be the thing it is scored on.
4. **Low false positives on merged code.** A tool that flags clean merged PRs teaches the agent to ignore it.
5. **Reuse must not mean editing other models.** Suggestions say "inherit and override here". Changing a
   parent so that inheritance works is reported by `scope` as a shared-code change.

## The tool: `/opt/tools/self_review`

One CLI shipped in every task image (`task/tools/self_review/`, copied to `/opt/tools/`). It prints a markdown
checklist; `--json` gives machine-readable output.

```
python /opt/tools/self_review <model> [all|parents|config|scope|standards|tests_docs] [--config /app/config.json]
```

The prompt ("Before you finish") will say: run it, fix what it reports or explain in your final report why
not.

### 1. `parents`: reuse what exists (parent_choice, delta_only)

For every class in `modeling_<model>.py`: the existing classes it could inherit from, with the number of
methods left to override and the normalized diff of each.
- Index the starting tree's `modeling_*.py` files: methods as normalized ASTs (modular renaming, alpha-renamed
  locals, no docstrings or type hints). Ported from the `modular-parent-finder` prototype: 1.6 s per query;
  recovered the MiniMax review suggestions; 2 of the 7 #50905 cases at rank 1.
- Rank by (methods to override, diff lines, near-match score).
- Flag: classes that subclass something but bypass it (`nn.Module.__init__(self)`, every method overridden);
  `nn.Module` classes with an exact existing match; methods copied from a parent with a small diff.
- Optional `--confirm`: forward-swap the top candidates on the tiny model and report bitwise equal or not.
  This catches equal computation that looks different in source, the #50905 blind spot.

### 2. `config`: canonical config, released paths only (config_canonical, released_paths_only)

- Config fields that neither the model nor the library reads (dead fields).
- Original-repo aliases and legacy fields: `rope_theta` / `rope_scaling` next to `rope_parameters`, renamed
  standard fields, "accepted for compatibility" code.
- Branches gated on a config value the released `config.json` never takes (`if config.x == "softmax"` when the
  release says `"sigmoid"`), found by AST and evaluated against the real config.
- Modules and parameters never used in a forward pass: build the tiny model, run forward and generate with
  hooks, list what was never called or read (e.g. MTP layers built but never run).

### 3. `scope`: what the patch touches (scope, shared_code_generic)

- Every changed file outside `models/<model>/`, `models/auto/`, the docs page and the model's tests, grouped by
  kind: shared library code, other models, utils, tests.
- Other models changed, including edits propagated by `check_copies` or the modular converter (diff of their
  modeling files against the starting commit).
- Model-specific branches in shared code: the model name or `model_type ==` in files outside the model's
  directory.
- Edits to unrelated mappings (auto classes entries of other models; the recurring `detr` edit).
Each item needs a justification in the final report or a revert.

### 4. `standards`: the library's standard building blocks (moe_standard, attention_interface, weights_loading, outputs_api)

Static checks on the model's files:
- experts as `nn.ModuleList` dispatched in a Python loop → fused 3D experts with `@use_experts_implementation`;
- attention not dispatched through `ALL_ATTENTION_FUNCTIONS` / `eager_attention_forward`;
- masks built by hand instead of `masking_utils` (`create_causal_mask`, ...);
- conversion scripts, or custom `WeightConverter`s in shared code, instead of the conversion mapping;
- hand-managed `output_attentions` / `output_hidden_states` / tuple accumulation instead of
  `_can_record_outputs`;
- host syncs and data-dependent Python control flow in forward (`.item()`, `.tolist()`), reported for
  `compile_safe`.

### 5. `tests_docs`: tests and honest docs (tests, comments_docs_honest, docs_page)

- Model tests: not using the standard causal-LM tester; skipped common tests and their reasons; no integration
  test.
- Docstrings and docs: checkpoints that aren't the model's own (copied from a parent's example), `{release_date}`
  placeholders, "for BC" / "for backward compatibility" / "kept for compatibility" in a new model, comments
  narrating the original or reference implementation.

## Validation

Each tool is checked on data we already have before it ships in an image:
- **Recall:** on agent patches (MiniMax rounds 0–5, DeepSeek rounds 1–6, earlier Sonnet runs), the tool should
  flag what the judges flagged in its categories. Measured per rubric item against the judge answers in
  `transformers-model-envs/data/v2/review_traces`.
- **False positives:** on merged PRs (MiniMax #42028, DeepSeek #45643, the tier-1 envs' merges), the tool should
  stay quiet, or flag only what the PR's own review raised.
- **Effect:** one revise round per env with the tool on vs off, compared on judge load (2–3 judge samples,
  because a single judge sample is noisy).

## Status

| tool | state |
|---|---|
| 1. parents | **built** (0faeeca). Recall vs judges' reuse issues 34/41 (MiniMax 11/11, DeepSeek 23/30); merged PRs 0–7 small-override findings; 1–4 s (30 s first index). Misses: equal computation written differently, duplication inside the new model, design issues |
| 2. config | **built**. Recall vs judges' config/released-path issues 28/32; merged PRs 2–21 findings, mostly real debt (e.g. DeepSeek's merged config has 8 unread fields); 2–3 s. Misses: TP plans, inherited code reading undefined fields, validated-but-unbranched knobs |
| 3. scope | **built** (6c7cabb): DeepSeek round 5 → 0 other models, round 6 → the 31 it refactored; not yet shipped in images |
| 4. standards | to build |
| 5. tests_docs | partly in `review_checks.py` (no_bc_shims); to build |

## Shipping

**Since 2026-11-25 the tools ship with the agent, not the task:** `AGENT=pi-sr` (`infra/harness/`) is Harbor's pi plus
a pi extension. Both arms run the same tasks, and with or without the tool is chosen at launch. That replaced the
`<m>_sr` task variants of the first two A/B rounds.
- **`pi_sr.py` (`PiSelfReview`):** finds the trial's task folder by its instruction, then builds the per-task data
  from its `tests/`: the graded checks (env.json subset, released config, fidelity and auto-mapping checks), and
  `parity/` for plain remote-code originals. It uploads them to `/opt/harness` in the sandbox, prebuilds the
  `parents` index, and runs pi with `--extension /opt/harness/self_review.ts`.
- **`self_review.ts`:** registers `self_review` (sections all/scope/config/parents/checks, 30 min limit) and
  `parity` (20 min) as pi tools, and appends one "Self-review tools" step to the system prompt. Because they are
  tools, there is no shell timeout for the agent to set too short. (In round 2, DeepSeek-V4-Pro killed the shell
  command and never saw the output.)
- **Staging:** `infra/publish.sh` puts `infra/harness/` plus `task/tools/self_review` and `parity.sh` under
  `harness/` in the jobs bucket, and `job.sh` copies them for `pi-sr`.

## First A/B result and what changed (2026-11-24)

Without the tool: 4/7 passed. With it: 3/7 (BLT left out). Every failure traced:
- **Dead config fields (`config_attributes`):** 4 trials (Hunyuan without the tool, MiMo both arms, A.X-K1 both arms).
  `config` listed most of the fields, but among 16–20 suggestions, and missed some of the check's own (e.g.
  `num_key_value_heads`, `layer_types`). **All four agents added their fields to the check's allowlist** in
  `utils/check_config_attributes.py`; the grader runs the starting commit's scripts, so that never counts.
- **MiniCPM3, with the tool:** a 2e-4 drift after a refactor prompted by `parents`. The agent's own parity check
  was weaker than the grader's.
- **LFM3, with the tool:** the padded row failed, because the prompt's padding rule wrongly forbade the library's
  conv-layer padding mask.
- **A.X-K1 equivalence:** an environment bug (the reference added a correction bias the original doesn't use);
  fixed with a reference fix.

Changes:
- **`checks`** (new, first in the output, "FAIL GRADING"): runs the graded repo checks with the starting
  commit's scripts swapped in, plus modular conversion, auto mappings and checkpoint fidelity, exactly as the
  grader runs them. It reproduces all the failures above.
- **`parity`** (`/opt/tools/parity/parity.sh`, for plain remote-code originals): the grader's comparison, with
  the agent's model against the original. It catches MiniCPM3 (1.97e-4) and LFM3 (padded 4.1965); a MiniCPM3
  re-run with it scored 1, bitwise.
- **`scope`:** a check-script edit now says it never counts and points to `checks`.
- **Prompt:** conv/recurrent layers zero padded states (`apply_mask_to_padding_states`); nothing else treats
  pads specially.
