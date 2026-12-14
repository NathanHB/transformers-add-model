The original implementation, in `/app/original/xlstm/`: the xLSTM repository; the model is `xLSTMLarge` in `xlstm/xlstm_large/`. Your model must load NX-AI/xLSTM-7b's checkpoint, directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. `/app/original/cpu_support/run_original.py` runs the original on CPU with `/opt/original/venv/bin/python`.

## Model specific

- The model takes an `attention_mask` but leaves it unused: pads run through the recurrence (this replaces the padding rule above).
- The log-prob tolerance is 3e-4.
