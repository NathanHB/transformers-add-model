# MIC reference fixes

A v1 task's oracle is the merged PR (`solution/oracle.patch`). Where the merged PR, run the way the MIC grader runs it
(the vendor's own release, converted by the PR's code, compared with the original on CPU in fp32), doesn't reproduce
the original, `<model>.patch` here fixes it. `mic/make_tasks.py` ships it as `solution/mic_reference_fix.patch`,
applied by `solve.sh` after the merged PR (`mic/install_fix.sh <model>` puts it in the jobs bucket's `tasks_mic_v1`).

Each fix is, in this order of preference: an upstream commit made after the merge, applied as it is to the model's
files; the same, hand-applied where the tree moved on; a fix of our own where upstream never fixed it (said so in
the patch header). Every patch starts with a header (ignored by `git apply`) naming its commits and the before/after.
Check one locally with `bash mic/oracle_local.sh <model> [extra.patch]` (CPU, tiny fixtures, one model at a time): it
applies what `solve.sh` applies, in order, including the task's own `reference_fix.patch` (build.py, from
`models/<m>.json`; 13 v1 tasks have one), so a fix here is written on top of that one. Local results are ARM
(macOS); the sandboxes are x86 (`topk` ties broke differently there: see deepseek_v4/v32 below).

`upstream_census.txt`: every commit on transformers main after each v1 merge that touches 3 models or fewer,
from which the upstream fixes were picked (only the ones the grader's comparison needs; a fix that changes nothing
the grader measures, e.g. bf16-only or training-only, isn't included).

| model | fix | source | merged PR vs original (MIC fixtures) | with the fix |
|---|---|---|---|---|
| nanochat | converter: `rms_norm_eps = finfo(float32).eps` (nanochat's `F.rms_norm` has no eps; the meta json has none) | ours (main still has 1e-6) | 6.5e-4 / 1.2e-4 | 0.0 / 0.0 |
| hunyuan_v1_moe | expert capacity, as the released gate | ours (2026-11-27, CHANGE_REQUESTS.md) | 6.9 / 3.8 | 0.0 / 0.0 |
| olmo_1124 | converter: a tokenizer it can't resolve is skipped, not fatal (`config.yaml` names `tokenizers/allenai_dolma2.json`, a path inside OLMo's package data) | ours (main unchanged) | converter crashes | 4.95e-6 / 1.29e-5 |
| deepseek_v32 | `num_local_experts -> n_routed_experts` (separate `num_experts` kept 256) | upstream #46818, deepseek_v32 config/modular part | crash | 0.0 / 0.0 (ARM); 1.1e-5 on x86 with the rebuilt fixtures (below) |
| deepseek_v3 | FP8 release on CPU: without a GPU, a pre-quantized checkpoint loads and is dequantized (FP8Linear -> nn.Linear, not marked quantized) | upstream #42511's behaviour, re-done for the 2025 loader | can't load (GPU required) | 7.1e-6 / 1.3e-5 (in the x86 image) |
| xlstm | #39769 (q/k/v names) + ours: release names `embedding_dim`/`num_blocks` win over defaulted `hidden_size`/`num_hidden_layers` (the kernel fix, #43209, is already the task's reference_fix.patch) | upstream + ours | can't load | 0.0 / 0.0 |

deepseek_v4 needs nothing here: the task's reference_fix.patch already has the upstream fixes (#45892, #45928; the
others, #46198 and #47486, change nothing measured), 0.0 / 0.0 on ARM.

**deepseek_v4 and deepseek_v32: platform-dependent fixtures (grader, fixed 2026-12-08).** Both models select keys
with `topk` over the indexer's scores, `sum_h w_h * relu(q_h . k)`. With 2 (v4) or 4 (v32) indexer heads in the MIC
tiny configs, a key scores exactly 0 whenever every head is negative (1 in 4 / 1 in 16), so 15-20% of query rows cut
the top-k inside a run of exact zeros, and ARM and x86 `torch.topk` break those ties differently. The `ref.pt` were
made on ARM (macOS), the sandboxes are x86: the reference implementation got 0.0 on ARM and 3-9 on x86, and every
agent scored 0 on both tasks. `models/deepseek_v{4,32}.json` ("mic_tiny_config") now have `index_n_heads: 16` (nothing else changed)
and the four fixtures were rebuilt (`fixture.py --native`, `native_ref.py`; the old ones are kept as
`.cache/mic-fx/<m>-native-<kind>.ties-bak`): no tie left at a real score (v32 keeps ties among masked `finfo.min`
keys in rows with fewer than 32 visible keys, which the attention mask keeps masked). Reference vs fixture: 0.0 on
ARM; on x86 (the task images) 1.1e-5 (v32) and 8.6e-6 (v4). Earlier agent results on these two tasks were graded
against the old fixtures.

Not fixable by a backport (the merged PR can't read the vendor's own pre-merge format; the vendor re-uploaded in
HF format instead): glm, youtu, minimax, longcat_flash, blt, cwm (facebook/cwm's pre-PR config is `model_type: llama`;
Meta changed it to Cwm on the Hub the day before the merge, agents pass with their own converter).

Grader-side changes made alongside (not reference fixes):
- `fixture-builder/release.py`: nanochat's and olmo_1124's `release/` hold the weights as meta-tensor stubs (vendor names, shapes,
  dtype, no data), checked against the checkpoint's parameter total: their PR converters read the weights.
- `task-template/tests/mic/fidelity_mic.py` (2026-12-09): where `release/` has stub weights, each converter is also run on the release
  without them, as before the stubs (an agent converter that loads the weights before writing its config stopped on
  the meta tensors: nanochat in mic-kimik31p-lean4-v1, a false fidelity failure; re-graded to pass).
- `task-template/tests/mic/fidelity_mic.py`: a converter's config is `<out>/config.json`, else the first `config.json` it wrote under
  `<out>` (olmo_1124's writes `<out>/tmp/config.json`, then needs the full model in memory to finish).
