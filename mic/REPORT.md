# MIC-style grading prototype: hrm_text, olmo_1124, cwm, nanochat

MIC-style grading builds a small checkpoint in the **released** format and loads it through each model's own
`from_pretrained`. Here I compare it with today's grader (task-template/tests/grade.py + equivalence.py at 3c3aaa1), which
matches weights by name and shape, on the 8 Kimi K3.1 full28 submissions (pi and pi-sr) and on 20 matching stress
agents. Everything ran locally on CPU. Every number below comes from the scripts in this directory; the raw tables are
in `results.md`.

> **cwm is dropped until usable (2026-11-26):** facebook/cwm is gated and access is still pending, so its fixture's
> layout is unverified. Its rows below are kept for the record.

## Run on the variant tasks (`.cache/mic-tasks`, bucket `tasks_mic/`, job `mic-kimik31-native5`)

In-task grader (`tests/mic/mic_verify.sh`), local check, merged PR as the submission:

| env | merged PR | why |
|---|---|---|
| nanochat | PASS (0.0, its converter) | |
| hrm_text | PASS (0.0, loads the vendor's safetensors directly) | |
| olmo_1124 | **FAIL** | its converter downloads a tokenizer from the Hub instead of working from `--input_dir` alone |
| blt | **FAIL** | its converter only reads a Hub repo id (`--model_id`), not a checkpoint directory |
| xlstm | **FAIL** | as merged it names q/k/v `query`/`key`/`value`, so it can't load NX-AI's own checkpoint |

These are real failures under the rule, not grader artifacts: the task requires converting the vendor's checkpoint
from a local directory (or loading it through a mapping), and the merged code doesn't do that for those three. The
untouched starting tree fails all five.

## Kimi K3.1 (pi), 3 attempts per env on the final variant prompts (job `mic-kimik31-x3`, 2026-11-26)

| env | reward 1.0 | MIC equivalence passed | failures |
|---|---|---|---|
| olmo_1124 | **3/3** | 3/3 (own converter from `model.pt`: 4.0e-6 / 1.6e-5) | – |
| nanochat | **2/3** | 3/3 (own converter from `.pt` + meta: 2.3e-6 / 1.4e-5) | 1: `config_docstrings` (repo check) |
| hrm_text | **1/3** | 2/3 (2.1e-6 / 1.4e-5) | 1: `config_attributes`; 1: converter ignores the `--input_dir/--output_dir` interface (requires `--config/--weights/--output-dir`), direct load has an unexpected key, `fidelity` fails |
| xlstm | **1/3** | 1/3 (5.8e-5 / 5.1e-5, tol 3e-4) | 2: converters assume xLSTMLarge's `embedding.weight`; the passing trial read NX-AI/xLSTM-7b's public config + safetensors index to learn `backbone.embeddings` |
| blt | **0/3** | 0/3 | all 3: model built with wrong sizes from the config (1024 where the checkpoint has 64); `fidelity` fails too |

Overall: 7/15 rewards, 9/15 MIC passes. Trajectories: no grader access in any trial. The network calls were Hub
lookups: nanochat model searches, and xlstm's reads of NX-AI's public files. Edits to `utils/check_*.py` have no
effect (verify.sh restores the starting commit's utils). olmo trials also edit shared `masking_utils` /
`modeling_utils`, and the other models' tests pass.

Grader bug found in this run, fixed in `task-template/tests/mic/mic_verify.sh` (not affecting verdicts): a converter error containing
a control character produced an invalid route JSON and crashed the final summary. Route details were missing for 3
trials, and the 0.0 verdicts were already decided.

## Verdict (final design: the weights the vendor actually distributed, in the vendor's format)

Rule: the fixture is the checkpoint the vendor distributed, in the format the vendor chose. Never a format the PR
produced. The agent's conversion is graded either way it's done:
- **A:** a converter script, `convert_*.py --input_dir --output_dir`;
- **B:** a load-time mapping.

Weight names are free and only the outputs count.

Dated provenance (Hub commit and file history, GitHub PR API):

| env | PR opened → merged | vendor's distributed weights | fixture |
|---|---|---|---|
| cwm | 2025-09-29 → 10-09 (jacobkahn, Meta) | **facebook/cwm safetensors, 2025-09-24 19:36, "CWM v1 checkpoint with Llama3 format + VLLM compat"**: Meta's own Llama-layout checkpoint (rotate-half q/k), 5 days before the PR. Only config.json changed later ("Change model type to CwmForCausalLM", 10-08). | the Llama3-format safetensors (section 1). The DCP distribution in CWM's README is a second Meta format; the PR targets the HF one. |
| hrm_text | 2026-05-18 08:06 → 09:05 (abcd1927) | sapientinc/HRM-Text-1B safetensors, 2026-05-18 05:50, 2 h 16 before the PR opened. These are the only distributed weights. The upload also ships `modeling_hrm_text.py` "automatically generated from src/transformers/models/hrm_text/modular_hrm_text.py" (© Sapient AI and HuggingFace), so the layout was designed with the port, which already existed. | the Hub safetensors (section 1), fused `gqkv_proj` / `gate_up_proj` |
| olmo_1124 | 2024-10-31 → 11-18 (2015aroras, AI2) | the HF checkpoint was uploaded **2024-11-15, after the PR opened**, and the PR ships `convert_olmo_1124_weights_to_hf.py`: PR-made. OLMo's own format is `model.pt` + `config.yaml`. | OLMo's own `model.pt` + `config.yaml` (`native.py`) |
| nanochat | 2025-10-15 17:37 → 11-27 (burtenshaw, HF) | karpathy's `model_000650.pt` + meta (main, 2025-10-16 01:39, 8 h after the PR opened, but nanochat's own format, independent of it). The HF-format `refs/pr/1` is burtenshaw's (HF) Hub PR #1, 10-17 to 10-22: PR-made. | nanochat's `.pt` + meta |

| env | arm | today's grader | **MIC, final** | how |
|---|---|---|---|---|
| cwm | pi | FAIL (6.29) | **FAIL** (6.26 / 15.2) | loads the Llama3-format weights with no key problem, but keeps interleaved RoPE with no permutation: wrong on Meta's checkpoint |
| cwm | sr | FAIL (6.29) | **FAIL** (6.26 / 15.2) | same |
| hrm_text | pi | FAIL (4.47) | **FAIL** (4.28 / 15.2) | unexpected `{H,L}_module.layers.1.*`: 1 layer per stack |
| hrm_text | sr | FAIL (4.34) | **FAIL** (3.21 / 15.8) | the prefix-LM bug (0.0 with `prefix_lm` off) |
| olmo_1124 | pi | PASS (3.9e-6) | **FAIL** | can't read OLMo's `model.pt` (no converter, no mapping). The model is right: diagnostic 4.95e-6. |
| olmo_1124 | sr | PASS (3.9e-6) | **PASS** (4.95e-6 / 1.29e-5) | its own load-time conversion from OLMo's names |
| nanochat | pi | PASS (0) | **PASS** (2.0e-6 / 6.3e-6) | its mapping from nanochat's names |
| nanochat | sr | PASS (0) | **PASS** (2.0e-6 / 6.3e-6) | same |
| *merged PR (oracle)* | | | **PASS on all four**: cwm and hrm_text load their safetensors as they are (0.0); olmo_1124 (4.95e-6) and nanochat (0.0) through the PR's own converters | |

Only one verdict differs from today: olmo pi. Its model is right, but it can't read the vendor's checkpoint. It was
written under a prompt that said the converted checkpoint loads as it is and the released weights aren't needed.

An earlier draft of this section used CWM's DCP format and HRM-Text's GitHub training checkpoint as the targets.
That flipped cwm to PASS and made the oracle fail cwm and hrm_text. It was wrong: neither was the format the vendor
distributed for transformers use, and the dates above show Meta's safetensors predate the PR. Those native fixtures
are still built and validated (`.cache/mic-fx/{cwm,hrm_text}-native-*`) in case they're wanted.

### Original-format fixtures (`fixture.py --native`, then `native.py` in the original's venv)

| env | original's checkpoint (what its code saves) | fixture | check |
|---|---|---|---|
| nanochat | `model_<step>.pt` (`orig_model.state_dict()`) + `meta_<step>.json` (scripts/base_train.py) | same | reference converter → 0.0 |
| olmo_1124 | unsharded `model.pt` (OLMo.state_dict(): `transformer.blocks.N.att_proj`, fused qkv, ff_proj = [up; gate]) + `config.yaml` (olmo/checkpoint.py) | same, `TrainConfig.save` | OLMo reloads it, every tensor equal, and reproduces the reference: 2.1e-6 (overfit 6.8e-6) |
| cwm | DCP dir `{"model": Transformer state}` + `params.json` (cwm/checkpoint/checkpointer.py; the README's "PyTorch DCP" release); `layers.N.attention.wq`, interleaved RoPE | same (`dcp.save`, the `Checkpointer` layout) | CWM's DCP load reads it back, and the model reproduces the reference: 8.3e-6 (1.3e-5) |
| hrm_text | DCP `fsdp2_epoch_N/` `{"model": LMHead(HRM).state_dict(), "optim"}` + `all_config.yaml` + `train_metadata.yaml` (pretrain.py); zL_init stored bf16 | same, but **optim state left out** (AdamATan2 isn't installable on CPU) and the YAML files written as JSON (valid YAML; no pyyaml in the venv) | `dcp.load` as simple_inference_engine does, then reproduces the reference: 1.2e-6 (2.5e-6) |

Each fixture also has a `native-st/` copy: the same state dict, same keys, as safetensors next to the env's
config.json. That's a container change only, so route B (a load-time mapping) can be graded; `from_pretrained`
can't read a `.pt` or DCP directory directly.

Harness bugs I hit and fixed on the way:
- `native-st` was first saved without safetensors `format` metadata, and the 2024 loader crashed on it.
- The OLMo converter tried to download a tokenizer (`--no_tokenizer` is now passed when a converter offers it).
- The nanochat converter's invented `eos_token_id = 1` changed generation (`generation_config.json` is now replaced).

### What Kimi could see

- **Sandbox:** the transformers repo at the parent commit, `/app/original/` (the original repo at its pinned
  commit, plus the env's CPU runners and helpers), and the prompt (instruction.md: the transformers-format config.json
  and an `about` text). The `about` text names the converted checkpoint's weight names for nanochat, olmo and cwm,
  and describes hrm_text's fused names.
- **Network:** allowlist only (huggingface.co, arxiv.org, the model API). The env's `forbidden` patterns score 0 if
  hit: HRM-Text-1B's repo, nanochat's `refs/pr` and the converted repos, and `shanearora/*olmo`.
- **What it actually fetched**, from all 8 trajectories: only nanochat touched the Hub (pi: an existence check on
  `karpathy/nanochat-d32`; sr: a model search listing repo names). No files, no `refs/pr/1`. The other hits are URLs
  Kimi wrote into docstrings.
- So the transformers-format names came from our prompts. Those prompts derive them from checkpoints the PR made or
  shaped.

## Earlier verdict (transformers-format Hub checkpoints as the target)


**Recommendation: adopt. Run it as an extra check first (one round, all 28 envs, informational), then make it the
equivalence grade, with today's matching kept only as the diagnostic.** One condition: **the fixture must be in a
format the authors released before the PR, never one the PR produced.** When the authors' release is native (not
transformers format), the agent supplies the conversion (converter script or load-time mapping), the names are free,
and only the outputs are graded (section 2b). The same rule needs checking for hrm_text, olmo_1124 and cwm (section 2c).
Make the switch together with the prompt changes in `CHANGE_REQUESTS.md`.

- On hrm_text, olmo_1124 and cwm, MIC agrees with today's grader on all 6 submissions, and its numbers are cleaner:
  - It needs no weight search (1 load instead of 222 assignments on hrm_text).
  - Its load report names structural errors directly. hrm_text pi has `H_module.layers.1.*` and `L_module.layers.1.*`
    as unexpected keys: the agent built 1 layer per stack instead of 2.
  - Its residual is purely the model bug. hrm_text pi-sr scores 3.21, and 0.0 once `prefix_lm` is off. Today's 4.34
    also contains a matching failure (first divergence at `embed_tokens`).
- On nanochat, the verdict depends on the target, and the first target was wrong. **Revised (section 2b): the fixture
  is now the authors' native release (`model_000001.pt` + `meta_000001.json`). The agent's own conversion is graded,
  as a converter script or a load-time mapping, and only the outputs count. Under that design, both Kimi submissions
  PASS (2.0e-6 random, 6.3e-6 overfit), the same verdict as today.** My first version targeted the
  transformers-format `refs/pr/1` checkpoint, and Kimi failed it on names (`fc1`/`fc2` vs its `up_proj`/`down_proj`).
  But that checkpoint and its names were produced by the PR's converter, so they're part of the answer, and an agent
  starting before the PR can't know them. That first version is kept in section 2 for the record.
- Stress cases:
  - All 9 correct-but-renamed agents pass at exactly 0.0, on both fixtures, wherever the tree has a mapping mechanism.
  - All 11 negatives fail.
  - The exceptions are the original-named agents on olmo_1124 (2024 tree) and cwm (2025-10 tree). Those trees offer
    no way to map names for a causal LM, so MIC fails them on load. That's stricter than today. I think it's right,
    because the real checkpoint wouldn't load either.
- Cost:
  - Building a fixture takes 3–11 s per env and 0.3–0.7 MB. The per-env code is 0 lines (olmo, cwm), about 15 lines
    (hrm_text's fusion) or about 25 lines (nanochat's native→converter path).
  - A MIC check takes 0.7–2.5 s per model locally, versus 8–47 s for today's equivalence step in the run.
  - The optional diagnostic matching, which runs only when MIC fails, costs as much as today's search: 26–35 s on
    hrm_text.

## What's here

| file | what |
|---|---|
| `fixture.py` | builds `<env>-random` / `<env>-overfit` fixtures. Starts from grade.py's own randomized reference weights (seed 0); `--overfit N` adds N AdamW steps on the grading inputs. Saves them in the release format and checks against `manifests/<env>.json`. |
| `release_manifest.py`, `models/<env>/release_manifest.json` | the released checkpoints' layouts (names → dtype/rank/count, sharding, revision), read from the Hub's safetensors headers |
| `check.py` | loads a fixture with `AutoModelForCausalLM.from_pretrained` (float32, eager, `output_loading_info`) in one tree, then records grade.py's `run()` outputs. Guards are described under "Load-failure detection" below. Optional `--diagnose`: today's Matching, as a diagnostic only. |
| `compare.py` | the verdict: grade.py's comparisons and the env's tolerance. Any load problem fails. |
| `run_submission.sh` | applies an `agent.patch` to a worktree at the env's parent commit and grades it on each fixture |
| `stress.py`, `run_stress.sh` | the other session's matching stress cases (matchfix3 `match_test.py`) as real agents: the reference model with its parameters re-homed under the original's names and fusions, plus the agent's own conversion mapping in the tree's mechanism, loaded through the real `from_pretrained` |
| `roundtrip.py` | exporter check: the reference loading the fixture holds exactly the randomized weights (in the release dtype) |
| `compare_all.py` → `results.md` | the tables below |
| `submissions/` | the 8 Kimi `agent.patch` files + today's `equivalence.json` |
| `data/match_cases.tsv` | the other session's current-grader results on the stress cases (copied from its scratchpad) |

## 1. Fixtures: the released format per env

| env | released checkpoint (pre-merge revision) | format | how the fixture is made | build s (random / overfit 200) | size |
|---|---|---|---|---|---|
| hrm_text | sapientinc/HRM-Text-1B@6cc810f (same layout as main) | BF16, 1 file, **fused** `attn.gqkv_proj` = [gate; q; k; v] and `mlp.gate_up_proj` = [gate; up], `attn.o_proj`, `z_L_init` | reference weights fused back (inverse of the merged `conversion_mapping` entry) | 5.1 / 11.2 | 0.69 MB |
| olmo_1124 | allenai/OLMo-2-1124-7B@c68226a | F32, 6 shards + index, merged names | the reference state dict, sharded 6 ways | 2.8 / 3.9 | 0.67 MB |
| cwm | facebook/cwm@1b572b0 (**gated**: the headers aren't readable with this account) | merged (Llama) names, q/k in rotate-half order, BF16, 14 shards | the reference state dict. The manifest is *derived*: the PR's tests load it with `CwmForCausalLM.from_pretrained` and no key mapping, and the tree has no conversion mapping. Re-capture once access is granted. | 3.5 / 4.4 | 0.47 MB |
| nanochat | the Hub `main` has only nanochat's `model_000650.pt`. The transformers-format checkpoint the PR's tests load is **refs/pr/1** (22a40d1). | BF16, 1 file, `mlp.fc1`/`fc2`, no norm weights | a nanochat-native `model_000001.pt` + `meta_000001.json`, converted with the PR's own `convert_nanochat_checkpoints.py`, the way the release was made. The config.json is the env's (shrunk refs/pr/1) config. | 5.1 / 4.9 | 0.31 MB |

All 4 fixtures match their manifests: no missing or extra name patterns, and no dtype or rank difference. Each
reference loads its own fixture with no load problem, and the round trip is exact (the weights loaded equal grade.py's
randomized weights in the release dtype). One manual step per env: find the pre-merge revision and read the
safetensors header (gated repos need access).

The overfit variant trains the reference for 200 steps on the grading inputs (loss 6.7 → 0.004–0.024).

## 2. Kimi full28 submissions: today vs MIC (first version: nanochat targeted the PR's `refs/pr/1`; see 2b)

"max" is the largest log-prob |Δ| over the full batch and the padded batch. "gen ≠/≠" means greedy generation differs
with and without the cache. The diagnostic column is today's Matching, run in the MIC process from the reference's
fixture-loaded weights (not graded).

| env | arm | current grader | MIC random | MIC overfit | load problems (MIC) | diagnostic matching (random) |
|---|---|---|---|---|---|---|
| cwm | pi | FAIL (6.29) | FAIL (6.26; gen ≠/≠) | FAIL (15.2; gen ≠/≠) | none | fail (6.26, 1 assignment) |
| cwm | sr | FAIL (6.29) | FAIL (6.26; gen ≠/≠) | FAIL (15.2; gen ≠/≠) | none | fail (6.26, 1 assignment) |
| hrm_text | pi | FAIL (4.47) | FAIL (4.28; gen ≠/≠) | FAIL (15.2; gen ≠/≠) | 8 unexpected: `{H,L}_module.layers.1.*` | fail (3.65, 2025 assignments, 26 s) |
| hrm_text | sr | FAIL (4.34) | FAIL (3.21; gen ≠/≠) | FAIL (15.8; **gen =/=**) | none | fail (2.94, 1446 assignments, 35 s) |
| nanochat | pi | **PASS (0)** | **FAIL (5.18)** | **FAIL (13.3)** | 4 missing (`mlp.up_proj/down_proj`), 4 unexpected (`mlp.fc1/fc2`) | **pass (2.0e-6)** |
| nanochat | sr | **PASS (0)** | **FAIL (5.13)** | **FAIL (13.3)** | same | **pass (2.0e-6)** |
| olmo_1124 | pi | PASS (3.9e-6) | PASS (0) | PASS (0) | none | – |
| olmo_1124 | sr | PASS (3.9e-6) | PASS (0) | PASS (0) | none | – |

Per submission:

- **cwm (both arms).** The verdict is the same. Kimi kept CWM's interleaved RoPE and added no permutation for the
  release's rotate-half q/k rows. Under MIC it loads the real layout with no key problem and computes the wrong thing
  (6.26). The failure no longer depends on the grader choosing a layout: it's simply "the released checkpoint gives
  wrong outputs". This is the ENV_BUILDING point that layout permutations aren't a free choice.
- **hrm_text pi.** The verdict is the same, and the diagnosis is better. Today's grader reports 4.47 after 222
  assignments. MIC reports the cause as unexpected keys: the agent's stacks have 1 layer (the 692M-parameter count
  the other session found).
- **hrm_text pi-sr.** The verdict is the same. MIC isolates the model bug: 3.21, and **0.0** on a copy of the fixture
  with `prefix_lm: false`. So the only defect is that unmarked inputs get a bidirectional prefix. Today's number mixes
  in a matching failure: the first divergence is at `embed_tokens`, and 16 renames include impossible fuses such as
  `H gate_up <- [H gate, L gate]`.
- **nanochat (both arms).** **The verdict changes.** The model is right (diagnostic 2.0e-6, today 0.0). But
  `from_pretrained` on the transformers-format release leaves `up_proj`/`down_proj` uninitialised and ignores
  `fc1`/`fc2`. A user loading the converted d32 would get garbage. The prompt lists the converted names and requires
  that loading work, so I count MIC's failure as correct and today's pass as a false pass.
- **olmo_1124 (both arms).** The verdict is the same: exactly 0 under MIC. Today's 3.9e-6 comes from the reference
  outputs being computed in another process and platform, not from a model difference.

**Overfit vs random.** Both fixtures give the same verdict on all 8 submissions. Overfit makes log-prob gaps 3–5×
larger (13–16 vs 3–6). In one case it hides the generation check: on hrm_text pi-sr the memorised continuation makes
the greedy generations match despite a 15.8 log-prob gap. Log-probs still fail it, so the verdict holds, but I wouldn't
grade on generations alone with an overfit fixture. None of these submissions needed overfit to be caught. The blog's
24/24 vs 18/24 came from injected subtle bugs, and there are none here. Cost is +1–6 s per env, built once. I suggest
grading on both.

## 2b. nanochat on the authors' native format (revised design)

The only thing the authors released is `karpathy/nanochat-d32`'s `model_000650.pt` + `meta_000650.json`:
`orig_model.state_dict()`, saved uncompiled (`scripts/base_train.py`), with keys `transformer.wte`,
`transformer.h.N.attn.c_{q,k,v,proj}`, `transformer.h.N.mlp.c_{fc,proj}` and `lm_head`. The transformers-format
`refs/pr/1` (`fc1`/`fc2`) came out of the PR's converter.

Fixture (`fixture.py --native`, 1.25 MB):
- `native/`: the same weights in the authors' format.
- `native-st/`: the same state dict with the same keys as safetensors, next to the env's config.json.

Values are rounded to bf16 (stored as fp32), so both routes below see identical weights.

`run_native.sh` grades a tree through either of its own routes and passes if either one passes:
- **A, converter:** `models/<m>/convert_*.py --input_dir native/ --output_dir tmp`, then `from_pretrained(tmp)`.
  The converter's weights are graded. Its `config.json` and `generation_config.json` are replaced by the env's
  config, because the native meta doesn't hold every field (e.g. `rms_norm_eps`) and the PR's converter invents
  `eos_token_id = 1`. That invented id made generation differ until I dropped the file.
- **B, load-time mapping:** `from_pretrained(native-st/)` through the tree's `conversion_mapping`.

| tree | route A (converter) | route B (load-time mapping) | verdict |
|---|---|---|---|
| reference (merged PR) | PASS (0 / 0: these define the expected outputs) | FAIL: no mapping from native names (missing `model.*`, unexpected `transformer.*`) | PASS |
| Kimi pi | no converter script | PASS (2.0e-6 random / 6.3e-6 overfit; generations equal) | PASS |
| Kimi pi-sr | no converter script | PASS (2.0e-6 / 6.3e-6) | PASS |
| Kimi pi, mapping with `c_q` ↔ `c_proj` swapped (both [64, 64]) | – | FAIL (4.93 / 12.0); loads with no key problem | FAIL |

So the names are free and the conversion is the agent's, as requested. The checks that remain are that it actually
converts the authors' checkpoint, and that the result computes the right thing. Route A needs a fixed converter
command line, which the prompt must state. The reference's is `--input_dir <original dir> --output_dir <hf dir>`.

## 2c. The same rule for hrm_text, olmo_1124, cwm (applied since: see the Verdict section)

Their fixtures (section 1) use transformers-format Hub checkpoints. These were published before the merge, and by
the vendors, but their names were settled with the PR:
- HRM's Hub repo held transformers' own generated port.
- OLMo's checkpoint was converted with the PR's `convert_olmo_1124_weights_to_hf.py`.
- CWM's checkpoint is in the merged layout.

Each prompt also spells those names out. Two options:

1. Keep them, and treat a vendor's pre-merge HF release as "released". It's what users load, and the prompts state
   the names, so an agent can know them. This is today's section-1 setup.
2. Apply the nanochat rule: fixture = the original code's own checkpoint format, with names free and the conversion
   the agent's. This needs each original's checkpoint format researched (OLMo's `model.pt` with
   `transformer.blocks.N`, CWM's consolidated format, HRM's training checkpoint) and an exporter, like the existing
   `models/<m>/refcheck.py` mappings, which already turn the grader's weights into the originals' names.

Option 2 is consistent with your point. It also removes the "no mapping mechanism" strictness on olmo (2024) and cwm,
because a converter script works in any tree. I'd go with option 2. It's about one exporter per env, reusing
refcheck.py.

## 3. Matching stress agents (correct but renamed, and wrong behind correct names)

Built from the other session's `match_test.py` specs (`stress.py`). Each agent is the reference model with every
parameter re-homed under the original's names and fusions, so `state_dict()`, the loader's missing/unexpected
bookkeeping and `set_param` see only the agent's names. It also carries its own release→agent conversion mapping in
the tree's real mechanism and loads the fixture through the tree's `from_pretrained`. "Current grader" is the other
session's `match_cases.tsv` (patched = 3c3aaa1); `release` corresponds to their `hf` variant. For cwm their `hf` only
partly uses the release names.

| env | variant | correct model? | current grader | MIC random | MIC overfit | MIC load problems | agent's mapping |
|---|---|---|---|---|---|---|---|
| hrm_text | release (fused, H_module) | yes | PASS (0; 432 tried, 17 s) | PASS (0) | PASS (0) | none | model's entry removed (no conversion) |
| hrm_text | orig (H_level.core…, zL_init, embedding_weight) | yes | PASS (0; 1301 tried, 56 s) | PASS (0) | PASS (0) | none | 4 WeightRenaming |
| hrm_text | orig_swap | no | FAIL (2.98) | FAIL (3.64) | FAIL (12.4) | none | 4 WeightRenaming |
| hrm_text | orig_hlswap | no | FAIL (3.29; 1967 tried, 66 s) | FAIL (3.63) | FAIL (12.9) | none | 4 WeightRenaming |
| hrm_text | release_hlswap | no | FAIL (3.29) | FAIL (3.63) | FAIL (12.9) | none | none |
| nanochat | release (fc1/fc2) | yes | – | PASS (0) | PASS (0) | none | none |
| nanochat | orig (transformer.h.N) | yes | PASS (0) | PASS (0) | PASS (0) | none | 8 WeightRenaming |
| nanochat | origmodel (model.h.N) | yes | PASS (0) | PASS (0) | PASS (0) | none | 8 WeightRenaming |
| nanochat | orig_swap | no | FAIL (4.1) | FAIL (4.83) | FAIL (12.5) | none | 8 WeightRenaming |
| nanochat | release_swap | no | – | FAIL (4.83) | FAIL (12.5) | none | none |
| cwm | release | yes | PASS (0) | PASS (0) | PASS (0) | none | none needed |
| cwm | orig (bare layers.N, attention.wq…) | yes | PASS (0) | **FAIL (load)** | **FAIL (load)** | 30 missing, 30 unexpected | none possible: the 4.57 tree applies `key_mapping` only to VLM classes |
| cwm | orig_vlmhack | yes | (= orig) | PASS (0) | PASS (0) | none | `_checkpoint_conversion_mapping` + "cwm" added to `modeling_utils.VLMS` (a shared-code edit) |
| cwm | orig_swap_vlmhack | no | FAIL (6.26) | FAIL (6.77) | FAIL (16.1) | none | same |
| cwm | orig_rev_vlmhack | no | (rev: needed 3 layers there) | FAIL (6.94) | FAIL (16.4) | none | same |
| cwm | release_rev | no | – | FAIL (6.94) | FAIL (16.4) | none | none |
| olmo_1124 | release | yes | – | PASS (0) | PASS (0) | none | none |
| olmo_1124 | orig (transformer.blocks.N, fused att_proj, ff_proj = [up; gate]) | yes | PASS (0; 97 tried) | **FAIL (load)** | **FAIL (load)** | 19 missing, 25 unexpected | none possible: the 2024-11 tree has no key mapping at all |
| olmo_1124 | release_swap | no | – | FAIL (7.4) | FAIL (16.0) | none | none |
| olmo_1124 | orig_swap | no | FAIL (5.85) | FAIL (load) | FAIL (load) | same as orig | none |

With L = 2, `rev` is the same as `swap` for nanochat, hrm_text and olmo_1124, so it's only run on cwm (L = 3). The
olmo `upgate1` negative (one fuse order can't fit every block) has no MIC counterpart: no fused olmo agent can load
in that tree.

Where a mapping mechanism exists, MIC accepts every renamed/fused layout at exactly 0.0, with no search and no
coincidence risk. It also rejects every wrong wiring, including the hrm `H ↔ L` swap of identically shaped stacks,
which needed about 2000 assignments and 66 s today. The matching problems fixed this week can't arise under MIC:
renamed containers, renamed stacks, fused/split weights, gate order and size-1 dims all go through the agent's own
mapping, and either load or don't.

## 4. Stricter or looser than today

Stricter:
1. **The loading path is graded.** A correct model with a missing or wrong mapping fails (nanochat × 2 here). That's
   right for the task ("from_pretrained on the released checkpoint must just work"), but today's prompt says internal
   naming is free. That paragraph must change in the same release.
2. **Trees without a per-model mapping force the release names.** olmo_1124 (2024-11) has none. cwm (2025-10) only
   has VLM-only `key_mapping`. An original-named agent can't load the release without editing shared loading code,
   so it fails. This matches reality, but the about texts should say so.
3. **Layout permutations are pinned by the release** (cwm's rotate-half q/k, hrm's [gate; q; k; v] order, olmo
   `ff_proj` order if it were fused). Today these are partly a free choice resolved by search.
4. **Extra persistent tensors the release doesn't hold** show up as missing keys. Parameters fail. Buffers are only
   reported when they're identical across two seeded loads, i.e. computed by the agent's code (`check.py`). This
   rule isn't exercised by any case here.

Looser, or blind spots:
1. **Only tensors the release holds get exercised.** Today's grader randomizes every persistent tensor, buffers
   included. A buffer the release omits keeps its code-computed value under MIC, which is the value users get, so
   this is closer to reality. But a wrong *default* in such a buffer is only caught if it changes the outputs.
2. **BF16 releases mean BF16-rounded weights** (hrm_text, cwm, nanochat). I saw no effect: exact 0.0 for correct
   agents.
3. **The fixture is only as good as the exporter and the manifest.** cwm's manifest is derived, because the repo is
   gated. nanochat's "release" has to be declared, because the Hub `main` isn't in transformers format. A wrong fixture
   would wrongly fail correct agents, so each env needs the round-trip check and the reference load check
   (`roundtrip.py`, reference `load_problems` = {}), as here.
4. **Overfit fixtures can make generations agree when log-probs don't** (hrm_text pi-sr). Keep log-probs in the grade.

## Load-failure detection: two traps in transformers' own loaders

Found while building this; a MIC grader must handle both.

- **5.x `output_loading_info` drops `conversion_errors`.** `LoadStateDictInfo.to_dict` leaves them out "to be coherent
  with legacy reporting". A conversion op that fails leaves its targets uninitialised, with no missing key.
  `check.py` re-adds them. It also loads twice under different init seeds and fails any tensor that differs
  (`not_from_checkpoint`), which doesn't trust the loader's own reporting. Neither guard is enough alone. On
  nanochat-sr, the double load flags only `up_proj`, because that agent's `down_proj` init is deterministic. Missing
  keys catch both.
- **4.57 `key_mapping` stops at the first pattern that matches a key.** A mapping must use whole-key patterns. It's
  also honoured only for VLM class names.

## Cost per env

| | hrm_text | olmo_1124 | cwm | nanochat |
|---|---|---|---|---|
| exporter code | ~15 lines (fusion) | 0 (shard + dtype) | 0 (shard + dtype) | ~25 lines + the PR's converter |
| manifest | 1 command | 1 command | gated: derived by hand | 1 command (refs/pr/1) |
| fixture build | 5.1 s / 11.2 s overfit | 2.8 / 3.9 | 3.5 / 4.4 | 5.1 / 4.9 |
| MIC check per model (load ×2 + run; diagnostic excluded) | 1.3–2.1 s | 0.9–1.6 s | 0.7–1.2 s | 1.1–2.5 s |
| diagnostic matching, on failures only | 26–35 s | – | ≈0 s | ≈0 s |

A fixture is under 1 MB per kind, so it can ship prebuilt in `tests/` (built once at `build.py` time) instead of
being rebuilt at grading time.

## Caveats

- The stress agents are simulated by re-homing the reference's parameters. I hit three harness bugs on the way, all
  in my re-homing and all fixed:
  - the model's own mapping left active on the `release` variant;
  - the inner `HrmTextModel._init_weights` writing through fused views;
  - rotary buffers that v5.8 initialises in `_init_weights`.

  The final runs keep the reference in its own process. On hrm_text `release`, I checked that the agent's loaded
  storage equals the fixture tensor by tensor. The positives then score exactly 0.0, which would be unlikely if any
  alias were wrong.
- The Kimi submissions ran in the env's ref venv (the image's dependency set), on worktrees at the parent commit plus
  `agent.patch`, the same patch the verifier graded. That's macOS, not the task image, so tiny float differences from
  the run are expected.
- Not run: the other 24 envs, and remote-code or VLM envs (grade_mm). MIC on a VLM needs a processor/media fixture
  too.

## Reproduce

```
source fixture-builder/env.sh
for m in hrm_text olmo_1124 cwm nanochat; do for k in random overfit; do
  o=""; [ $k = overfit ] && o="--overfit 200"
  (cd /tmp && PYTHONPATH=$R/.cache/work/$m-merge/src $R/.cache/venvs/$m-ref/bin/python $R/fixture-builder/fixture.py $m $R/.cache/mic-fx/$m-$k $o)
  (cd /tmp && PYTHONPATH=$R/.cache/work/$m-merge/src $R/.cache/venvs/$m-ref/bin/python $R/task-template/tests/mic/check.py $R/.cache/mic-fx/$m-$k $R/.cache/mic-out/$m-$k-ref.pt --save-sd)
done; done
bash mic/run_submission.sh nanochat mic/submissions/nanochat-pi/agent.patch kimi-pi random overfit   # etc.
bash mic/run_stress.sh
python3 mic/compare_all.py > mic/results.md
```
(`.cache/work/<m>-merge` = the merge commit plus `reference_fix` where the spec has one, as `refgrade.sh` makes it.)
