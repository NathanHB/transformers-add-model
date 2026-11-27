#!/bin/bash
# Re-run the four decoder-attention comparisons (fp32, plus bf16 for molmo2's norm-cast question).
cd "$(dirname "$0")"
export TRANSFORMERS_VERBOSITY=error
R() { PYTHONPATH=trees/$1/src .venv/bin/python run_attn_case.py "${@:2}" 2>&1 | grep -v "Redirects\|^E1118\|^W1118\|^\[transformers\]" > results/$2.log; }
R lara_mini lara_mini lara_mini LaraMiniAttention --gt exaone4:Exaone4Attention --orig qwen3:Qwen3Attention --no-rope-on full_attention
R lfm3 lfm3 lfm3 Lfm3Attention --gt step3p7:Step3p7Attention --orig qwen3:Qwen3Attention
R molmo2 molmo2_olmo molmo2 Molmo2Attention --gt olmo2:Olmo2Attention --orig olmo2:Olmo2Attention --extra '{"qk_norm_type":"olmo"}' --layers full_attention
R molmo2 molmo2_qwen3 molmo2 Molmo2Attention --gt qwen3:Qwen3Attention --orig olmo2:Olmo2Attention --extra '{"qk_norm_type":"qwen3"}' --layers full_attention
R molmo2 molmo2_olmo_bf16 molmo2 Molmo2Attention --gt olmo2:Olmo2Attention --orig olmo2:Olmo2Attention --extra '{"qk_norm_type":"olmo"}' --layers full_attention --dtype bfloat16
R molmo2 molmo2_qwen3_bf16 molmo2 Molmo2Attention --gt qwen3:Qwen3Attention --orig olmo2:Olmo2Attention --extra '{"qk_norm_type":"qwen3"}' --layers full_attention --dtype bfloat16
