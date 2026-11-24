Add the **$model** model architecture ($name) to the `transformers` repo checked out at `/app/transformers`
(editable install, CPU-only torch, no GPU). The model class users load is `$arch`, with
`model_type = "$model_type"`.

## What you start from

The original implementation, in `/app/original/$original_dir/`: $original_about.
$hub_line

It is the specification. Your model must compute exactly what it computes: port its computation, written
the transformers way. Where it and what you remember about similar models disagree, the original wins.

The released checkpoint's `config.json`:

```json
$config
```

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
- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` on the released
  checkpoint must just work, with the checkpoint's own config.json and weight names (use the
  conversion mapping, not a conversion script, when the layout you choose differs).

## Requirements

- Write `src/transformers/models/$model/modular_$model.py` and generate the configuration/modeling files with
  `python utils/modular_model_converter.py --files src/transformers/models/$model/modular_$model.py`.
- Register it like the existing models: `src/transformers/models/__init__.py`, the auto mappings in
  `src/transformers/models/auto/`, the model's `__init__.py` (copy the pattern of an existing model's, e.g.
  `src/transformers/models/llama/__init__.py`), a doc page in `docs/source/en/model_doc/$model.md` listed in
  `docs/source/en/_toctree.yml`.
- `AutoConfig.for_model("$model_type", **config)` with the config.json above, unchanged, must work, and so
  must building `$arch` from it (on the `meta` device: it doesn't allocate the weights).
- Padding works the way it does in every transformers model, including when the original code has no
  attention mask at all (then this is how you extend it): the model turns `attention_mask` into attention
  masks with `masking_utils` (`create_causal_mask`, `create_sliding_window_causal_mask`, ...), and those masks
  only mask attention scores. Positions come from `position_ids` (by default `0..seq_len-1`, not shifted for
  padding). Convolution and recurrent (state-space) layers are the one exception, as in the library's Mamba
  and LFM2 models: zero the padded positions' states before them (`apply_mask_to_padding_states`), so padding
  doesn't leak into the real tokens' windows. Nothing else treats padded tokens specially: don't drop, gather,
  re-align or re-pool them (in MoE routing, KV compression or anywhere else). A left-padded batch must run
  through the same code path as an unpadded one.
- Supporting it may need changes to shared library code. Keep them backward compatible and don't touch
  other models: existing models' tests are run too.
- Write tests in `tests/models/$model/` in the style of the repo's other model tests.
- The repo checks must pass: `make check-repo` (it runs ruff, `check_copies`, `check_modular_conversion`,
  `check_dummies`, `check_repo`, `check_inits`, `check_config_attributes`, `check_docstrings`, ... and
  reports each). Don't run `make fix-repo` blindly: it rewrites files across the repo, including other
  models'; fix what a check reports by hand, or run the one fixer you need.

## Check it against the original

You have the original running here, so check your model against it instead of trusting that it looks
right:
- Build both from the same small config (same structure as the config.json above, small sizes), give the
  original random weights, save them, and load the same weights into your model (renaming where your
  layout differs). Run the original with `/opt/original/venv/bin/python`, yours with `python`.
- Compare log-probabilities on a batch, on a left-padded batch with its `attention_mask` (real positions),
  and greedy generation of at least 30 tokens with and without the cache. They must agree to about 1e-5.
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

Grading: your model is built from a shrunk version of the checkpoint's `config.json` (through `AutoConfig`
and `$arch`), given random weights, and must give the reference implementation's log-probabilities
(left padding included) and greedy generations, with and without the cache. Weights are matched by name and
shape, so internal naming is yours. Also graded: the repo checks, the real config.json through the public
API (the checkpoint's parameter count), existing models' tests, and the leak check.
