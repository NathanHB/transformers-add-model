The original implementation, in `/app/original/LFM2-1.2B/`: the released Hub repo without its weights (config, tokenizer, remote code `modeling_lfm2.py`). Your model must load this repo's released checkpoint (its safetensors), directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. Run the remote code with `/opt/original/venv/bin/python` (`trust_remote_code=True`).

## Model specific

- The remote conv layers ignore `attention_mask`; yours must zero padded positions before the convolution (the padding convention above).
