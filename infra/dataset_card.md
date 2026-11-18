---
license: apache-2.0
tags:
- harbor
- agents
- transformers
pretty_name: transformers-add-model
---

# transformers-add-model

[Harbor](https://github.com/harbor-framework/harbor) tasks: add a model architecture to 🤗 transformers from
its original code. Each folder is one task, built by `build.py` in the `transformers-add-model` repo.

| task | model | PR | level |
|---|---|---|---|
| `minimax_m2/` | MiniMax-M2.5 (Hub remote code) | huggingface/transformers#42028 | 2 |
| `deepseek_v4/` | DeepSeek-V4-Flash (DeepSeek's inference code, GPU kernels with CPU versions) | huggingface/transformers#45643 | 3 |

Each task contains:
- `environment/`: Dockerfile, the original code and tools.
- `instruction.md`: the prompt.
- `tests/`: the verifier, with logprob equivalence against the merged code, the repo checks, a
  fidelity check and a leak check.
- `solution/`: the oracle, which is the merged PR minus its tests.

```bash
hf download SaylorTwift/transformers-add-model --repo-type dataset --local-dir tasks
harbor run --path tasks --agent claude-code -m anthropic/claude-sonnet-4-5-20250929
```

**Private:** `tests/` and `solution/` contain the reference implementation and the grader. An agent
that can read this dataset can read the answer.
