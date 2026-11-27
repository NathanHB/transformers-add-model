# Task: proof of concept — RL envs for "add a new model to transformers"

You're working for Nathan Habib (Hugging Face, evals / agent harnesses; GitHub `NathanHB`).
Work in `~/repos/transformers-model-envs/`. Goal: a **fast proof of concept**, not a full system.

## Context

Idea (from Nathan's notes, 2026-10-28): use a harness-optimization loop (evaluate → inspect
trajectories → change tools / system prompt → repeat) to optimize a coding harness like Pi for
one recurring task: **adding a new model architecture to `huggingface/transformers`**.
That needs RL environments mined from real history:

- each env = transformers repo at the **parent commit** of a past "Add <Model>" PR
- input = the task (add model X) + what the PR author had: reference implementation / paper / Hub config
- reward = the PR's own tests (`tests/models/<x>/`), plus repo checks
  (`utils/check_modular_conversion.py`, `make fix-copies` / `utils/check_copies.py`, doc checks)

Open questions this PoC should answer with numbers:
1. How many past model-addition PRs are clean enough to become envs?
2. Are the tests fast enough (CPU, non-slow) to use as a reward?

Nathan's existing env work is in `~/repos/pi-envs` — read its README / layout first and
**match its env format** where it makes sense, so these envs plug into the same tooling.

## Steps

1. **Mine candidates.** With `gh`, list merged PRs to `huggingface/transformers` from roughly the
   last 12 months that add a new model (title like "Add <Model>", and the diff adds a new
   `src/transformers/models/<name>/` dir with a `modular_<name>.py` and
   `tests/models/<name>/test_modeling_<name>.py`). Save `candidates.jsonl`
   (pr number, title, model name, merge commit, parent commit, files changed, +/- lines, has modular,
   has tests, touches files outside the model dir besides the usual auto/docs registrations).
   Score "clean" vs "messy" and say why.
2. **Get the repo.** Blobless clone (`git clone --filter=blob:none`) of transformers into
   `./transformers`. Don't download big model weights.
3. **Build 3 envs** from the cleanest small candidates: `envs/<model>/` with the task prompt,
   metadata (parent commit, PR link, reference sources), and a `verify.sh` that runs the PR's
   model tests (`-m "not slow"`, CPU) + modular/copies checks and prints a pass/fail reward.
4. **Validate one env end to end** in an isolated venv (`uv`): at the **merge commit** verify.sh
   passes (oracle), at the **parent commit with only the tests copied in** it fails. Record wall time.
   This is the key proof. If the install or tests are too heavy, say so and narrow the test selection.
5. **Write `README.md`** with: what was built, the candidate counts (total / clean), per-env test
   runtime, what broke, and recommended next steps (e.g. run Pi on one env, which tools the
   harness would need: "find closest existing model", modular-file helper, test-subset runner).

## Rules

- Keep it local. Don't push, open PRs, comment on GitHub, or post anything.
- Prefer fast and small over complete: 3 working envs beat 30 half-built ones.
- If something is blocked (auth, disk, install), write down what and keep going with the rest.
- When done, finish with a short summary of results and the path to README.md.
