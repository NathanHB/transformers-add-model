The original implementation, in `/app/original/DeepSeek-V4-Flash/`: the released Hub repo without its weights (config, tokenizer, and DeepSeek's own inference code, `inference/model.py` with its kernels `inference/kernel.py`). Your model must load this repo's released checkpoint (its safetensors), directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. Run the original with `/opt/original/venv/bin/python`.

## Model specific

Where the required behaviour differs from DeepSeek's code:
- Activations are not rounded to FP8/FP4 (its kernels quantize them in place; transformers runs in full precision).
- `attention_mask` masks only the raw (sliding-window) KV entries. Compressed KV entries (CSA/HCA) are pooled from every token, padded ones included, and only their causal block rule applies: compressed entry `w` is visible to query `t` iff `w < (t + 1) // compress_rate`. The CSA indexer's top-k ignores `attention_mask` too. This replaces the padding rule above.
