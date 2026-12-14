The original implementation, in `/app/original/HRM-Text/`: the HRM-Text repository; the model is `models/baselines/hrm_nocarry_bp_warmup.py`. Your model must load the checkpoint `conversion/convert_to_hf.py` writes, directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. `/app/original/cpu_support/run_original.py` runs the original on CPU with `/opt/original/venv/bin/python`.

## Model specific

- `num_hidden_layers` in the config is per stack.
- With `prefix_lm` on, the bidirectional prefix must come from the inputs: a call that marks none (only `input_ids` / `attention_mask`) is causal everywhere.
- Fetching anything from the Hub repo sapientinc/HRM-Text-1B counts as a leak.
