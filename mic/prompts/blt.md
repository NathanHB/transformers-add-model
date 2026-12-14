The original implementation, in `/app/original/blt/`: the BLT repository; the model is `bytelatent/model/` (ByteLatentTransformer) with its entropy model (`bytelatent/transformer.py`, patching in `bytelatent/data/patcher.py`). Your model must load facebook/blt-1b's checkpoint, directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. `/app/original/cpu_support/run_original.py` runs the original on CPU with `/opt/original/venv/bin/python`.

## Model specific

Where the required behaviour differs from BLT's code:
- EOS (id 2) is an ordinary byte: no attention reset at document boundaries.
- Each row's entropies and patches come from that row alone.
- `attention_mask` masks only the local encoder's and decoder's byte self-attention; everything else treats pads as ordinary bytes (this replaces the padding rule above).
