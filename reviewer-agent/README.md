# reviewer-agent

Reviews an agent's model addition the way a transformers maintainer would, so that runs can be compared on review
load (blocking 4, major 2, nit 0.5) as well as on the grader's pass/fail.

```
python3 reviewer-agent/review.py <trial dir> [...] [--jobs N]     # -> <trial dir>/review.json
```

A trial dir is a Harbor trial of a v1 task (`<model>__<id>/` with `verifier/agent.patch`; `hf buckets sync` it from the
jobs bucket). The reviewer is Claude Sonnet through `claude -p` with read-only tools, on a snapshot of transformers at
the task's starting commit with the patch applied (build.py's `.cache/transformers` history). It reviews the whole PR,
generated files and conversion scripts included, in four passes and a merge (`max_judge.py`):

| pass | looks at | with |
|---|---|---|
| reuse | classes re-implemented instead of inherited, attention, outputs, init | `atlas.json` (the canonical atlas: existing block classes and their bases), `atlas_catalog.py` |
| config | the config class, branches no released checkpoint takes, weight loading | `config_catalog.py` (every config class of the tree) |
| rest | tests, docs, public API, scope, naming, style | |
| conventions | the maintainers' rulebook, rule by rule | `rulebook/` (mined from maintainer review comments) |

Prompts: `prompts/max.md` (shared), `prompts/max_passes.json` (per pass), `prompts/checklist_v2.json` (the asks);
answer schema: `rubric.json`. It is told the repo checks already passed, so it doesn't flag registration the checks
cover. About $2 and a few minutes per trial.

To show a review on GitHub: `open_agent_prs.py <owner/repo> <trial dir>...` opens one PR per trial on a fork (base =
the starting commit, head = the agent's patch), and `post_review.py <trial dir>/review.json <trial
dir>/verifier/agent.patch <owner/repo> <pr> [--replace]` posts the issues as inline comments.

Calibration (how the judge was chosen: it raises about 60% of real maintainer comments exactly, 90% loosely, on the
27 v1 PRs) and the earlier judges are in hf://buckets/SaylorTwift/transformers-add-model-legacy/judge.
