The original implementation, in `/app/original/DeepSeek-V3.2-Exp/`: the released Hub repo without its weights (config, tokenizer, and DeepSeek's own inference code, `inference/model.py` with its kernels `inference/kernel.py`). Your model must load this repo's released checkpoint (its safetensors), directly or via a `convert_*.py --input_dir --output_dir` script or a conversion mapping. Run the original with `/opt/original/venv/bin/python`.

## Model specific

Where the required behaviour differs from DeepSeek's code:
- Activations are not rounded to FP8 (the MLA latent and the indexer's q/k).
- The router's correction bias (`e_score_correction_bias`) is in every MoE layer (the inference code builds it only at the released size).
- The indexer's scores get the same attention mask as attention, so padded positions are never among a token's top-k keys.
