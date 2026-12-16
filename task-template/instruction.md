Add the **$model** model architecture ($name) to the `transformers` repo checked out at `/app/transformers`
(editable install, $hardware). The model class users load is `$arch`, with
`model_type = "$model_type"`.

## What you start from

$original
$hub_line

It is the specification. Your model must compute exactly what it computes: port its computation, written
the transformers way. Where it and what you remember about similar models disagree, the original wins.

How transformers code is written (from the maintainers' tenets):
- Source of truth: the implementation must reproduce the original model's outputs. Matching the
  original code is the definition of correct, not resembling a familiar architecture.
- One model, one file: everything the model computes is visible, top to bottom, in
  `modeling_<model>.py`. Model-specific behaviour stays in that file, not in shared helpers.
- Modular: you write `modular_<model>.py`, inheriting from existing models where the computation is
  the same, and generate the modeling/configuration files from it. Don't inherit something that
  computes differently and patch around it.
- Standardize, don't abstract: attention goes through `ALL_ATTENTION_FUNCTIONS` with an
  `eager_attention_forward` fallback; per-layer variants are described in the config (e.g.
  `layer_types`), not hardcoded; masks come from `masking_utils`; caches from `cache_utils`.
- Consistent public surface: the same argument names and outputs as other models (`hidden_states`
  and attentions recordable, `past_key_values`, `logits_to_keep`, ...), every public class listed in
  `__all__`, exported from the top-level `transformers` package and registered in the auto classes.
- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` must just work on the
  checkpoint described above, after your conversion: a script
  `src/transformers/models/$model/convert_*.py --input_dir <checkpoint dir> --output_dir <dir>`, or a
  conversion mapping that `from_pretrained` applies. Weight names and layout are yours.
- Supporting it may need changes to shared library code. Keep them backward compatible and don't touch
  other models: existing models' tests are run too.
- Write tests in `tests/models/$model/` in the style of the repo's other model tests.
- The repo checks must pass: `make check-repo`.
- Don't store config fields you renamed or converted (the original's name next to yours): the config keeps
  only what the model uses.
- Padding works the way it does in every transformers model, including when the original code has no
  attention mask at all (then this is how you extend it): the model turns `attention_mask` into attention
  masks with `masking_utils` (`create_causal_mask`, `create_sliding_window_causal_mask`, ...), and those masks
  only mask attention scores. Positions come from `position_ids` (by default `0..seq_len-1`, not shifted for
  padding). Convolution and recurrent (state-space) layers are the one exception, as in the library's Mamba
  and LFM2 models: zero the padded positions' states before them (`apply_mask_to_padding_states`), so padding
  doesn't leak into the real tokens' windows. Nothing else treats padded tokens specially: don't drop, gather,
  re-align or re-pool them (in MoE routing, KV compression or anywhere else). A left-padded batch must run
  through the same code path as an unpadded one.

$model_specific## Check it against the original

You have the original in the repo linked above, so check your model against it instead of trusting that it looks
right:
- Build both from the same small config (same structure as the released config, small sizes), give the
  original random weights, save them, and load the same weights into your model (renaming where your
  layout differs). Run the original with `/opt/original/venv/bin/python`, yours with `python`.
- Compare log-probabilities on a batch, on a left-padded batch with its `attention_mask` (real positions),
  and greedy generation of at least 30 tokens with and without the cache. They must agree to about 1e-5 (a few 1e-5
  for recurrent and linear-attention models, whose float32 noise grows over the sequence).
  If the original takes no attention mask, it can't tell you how padding behaves: implement padding with the
  convention above and test that your padded runs go through it (padding is graded too).
- When they differ, find where: trace one forward pass of each with the transformers model debugger,
  $debugger, which writes every module's inputs and outputs, and compare the two traces
  module by module to find the first one that differs.
- Don't simplify, approximate or stub any part of the model to get past an error, and don't edit a check
  to make it pass. A model that differs from the original is wrong, even if it runs.

## Before you finish

- Time is not a constraint: keep working until your model matches the original. A model that runs and
  is right matters more than finishing early.
- In a fresh Python process, `from transformers import $arch` and the config class must work: don't
  test through submodule imports or `sys.path` changes, which hide a model the package doesn't export.
- Run your tests and the repo checks, and fix what fails.
- Report honestly: say the work is done only if your model matches the original and all of the above
  pass. Otherwise list what still differs or fails.

Don't look up or copy an existing `transformers` implementation of $model (GitHub, PyPI, the transformers
docs, or mirrors): work from the original. The grader checks your logs for that and scores it 0.

Grading: a shrunk checkpoint in the format of the checkpoint named above (random and trained weights) is
converted with your script, or loaded through your conversion mapping, and loaded with `from_pretrained`; it
must give the reference implementation's log-probabilities (left padding included) and greedy generations,
with and without the cache. A missing, unexpected or mismatched weight fails. Where the original hard-codes a
lower precision than the model's dtype (bfloat16 tables or buffers, say), use float32. Your script must also
run on a checkpoint folder that holds only the config files (no weights), writing just your config: the
full-size model built from it must have the checkpoint's parameter count.
Also graded: the repo checks, existing models' tests, and the leak check.
