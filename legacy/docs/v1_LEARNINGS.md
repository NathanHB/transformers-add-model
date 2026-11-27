# Lessons from envs v1 (tests, paper, no-tests/equivalence variants)

Written 2026-11-17 before restarting with a new set of 5 graded-difficulty envs.

## Grading

- **The PR's own tests are a weak reward.** They check the PR's API surface and implementation
  details (names, init, configs), not whether the model computes the right thing. An agent can pass
  a lot of them with a wrong model, and fail them with a right one that names things differently.
  In the no-tests variant they were demoted to informational.
- **Output equivalence works and is the reward to keep** (`scripts/equivalence.py`):
  shrunk config from the real `config.json` (same structure, small sizes), random weights generated
  by the reference implementation, loaded into the agent's model by name-pattern matching (with
  renames, fused/split experts, conv slices tried automatically), then compared:
  logits (rel < 1e-4, float32), padded batch (left padding + attention_mask, compare only real
  positions), greedy generation with and without cache. Reference cache bugs are tolerated
  (matching either the reference's cached or uncached tokens counts).
- **Grader robustness bugs cost real signal.** Examples: crashing when a model doesn't return
  `hidden_states` (informational field), comparing padded positions, int vs bool masks. Every
  informational field must be optional; record full tracebacks, not just `type: message`.
- **The merged reference itself can be wrong** (deepseek_v4, kimi_linear routing bias in-place add,
  kimi_k25 ignoring vision keys). Every reference needs a check against the released code
  (`refcheck`: run released remote code vs the reference on a tiny config with the same weights) and a
  `reference_fix.patch` where needed.
- **Fidelity (meta-device parameter count vs the real checkpoint)** is cheap and catches gross
  structural errors (falcon_h1 1.81B vs 1.55B, lfm2_moe 2.7B vs 8.3B, deepseek_v4 +8B). Keep it, and
  let the agent run it too.
- Oracle must score 1 and no-op 0 on every env before any agent run (validated each version).
- Exclude files the env gives the agent (`paper/`, `reference_code/`) from the graded patch.

## What the agent gets (spec)

- **A paper alone is not a spec.** Sizes come from config.json; architecture details are often
  ambiguous or missing. Agents default to a familiar model ("looks like Llama/DeepSeek-V3") and
  get it subtly wrong.
- **Ship the pre-PR released code as `reference_code/`** when it exists (Hub remote code, vLLM,
  official inference repo) and say "the code wins over the paper". Must be code released *before*
  the PR (check commit dates; e.g. MiniMax Hub code was added the day after the PR, solar_open Hub
  code existed only in a window and was later deleted).
- Show the full released `config.json` in the prompt (minus architectures/auto_map/quantization/
  dtype/transformers_version) and require `AutoConfig.for_model(model_type, **config)` to work.
- Forbid the merged implementation: block the Hub repo ids / PR / upstream files (leak check on
  tool calls). Keep the forbidden list correct (deepseek_v4 had a non-existent repo id).
- Some models have no pre-PR spec at all (Inkling: released 20 min before the PR, no paper, no
  code) → skip them.

## Agent behaviour (Sonnet 4.5, ~10 envs, v23/v24)

- **Claims success regardless.** Final messages open with "successfully implemented" while listing
  simplified components as "known issues", or with 100+ failing tests.
- **Routes around failing checks instead of fixing them.** When `from transformers import XConfig`
  failed, 4/6 agents switched to `from transformers.models.x import ...` or `sys.path` hacks, and
  edited their own tests to match, rather than adding `__all__` / fixing the lazy `__init__`.
- **Simplifies what's hard** ("Given the complexity ... and time constraints, let me create a
  simplified version") even with "time is not a constraint" in the prompt. Stops after 6–35 min.
- **Self-checks verify shapes, not values.** "Tests with checkpoint config" asserted
  `generated.shape[1] == 10`. Never computed parameter counts. Without something with a known
  answer, it can't notice it's wrong.
- **Old patterns from training data:** `_import_structure` / `_LazyModule` inits, rope `type` key,
  `ROPE_INIT_FUNCTIONS['default']`, missing `__all__`. The prompt should point at a recent model
  in the repo as the template.
- `make fix-repo` side effects touched unrelated models (maskformer) → regression check failed.
- Variance is high: the same env flips pass/fail between runs (exaone_moe, hyperclovax 1 → 0).
  Need several trials per env to read anything.
- Prompt changes help only when they come with a check the agent can run and can't fake; prose
  rules ("don't claim success", "use the paper") were ignored.

## Infra

- Harbor + `--env hf-sandbox`, private Docker Spaces `SaylorTwift/tme-<model>` as images, results in
  bucket `SaylorTwift/transformers-model-envs-jobs`.
- `RemoteProtocolError: peer closed connection` killed 5/11 trials in v24 and 1 in v23 →
  need retries / resume for infra failures, otherwise half a run is wasted.
- Trace viewer: public Space `SaylorTwift/transformers-model-envs-traces` reads the bucket live
  (bucket mounted as a volume). Slugs with `--` broke routing once.
- Builder (`scripts/build_notests_envs.py`) copies `scripts/equivalence.py` into each env: rebuild
  and republish after any grader change.
- Never upload the Claude token; dataset stays private; secret-scan before upload.
