The original implementation, in `/app/original/ERNIE-4.5-21B-A3B-PT/`: the released Hub repo without its weights (config, tokenizer, remote code `modeling_ernie4_5_moe.py`). Your model must load this repo's released checkpoint (its safetensors), directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. Run the remote code with `/opt/original/venv/bin/python` (`trust_remote_code=True`).

## Model specific

- RoPE positions apply per row (the remote code only handles one row; `/app/original/batched_rope.py` patches it for comparisons).
- No token is dropped by expert capacity.
