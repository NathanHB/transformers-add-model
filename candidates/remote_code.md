# Models added from Hub remote code (trust_remote_code)

Found by: every model dir added to transformers since 2024-09 → its Hub checkpoint → the last Hub commit before the
merge had `modeling_*.py` / `auto_map` (the MiniMax-M2 pattern). 53 of 296 match; 31 lookups failed (gated repos),
so the list is a lower bound. Text decoders below (the logprob grader applies); `gpu` = GPU-only imports in the
remote code, `guarded` = behind a try/except with a fallback.

| merged | model | PR | review comments | +lines | Hub repo (pre-merge rev) | remote code | gpu deps |
|---|---|---|---|---|---|---|---|
| 2026-08-16 | step3p7 | #46658 | 156 | 3767 | stepfun-ai/Step-3.7-Flash @ 5f624407 | 55 KB | - |
| 2026-07-01 | mimo_v2_flash | #45144 | 109 | 1692 | XiaomiMiMo/MiMo-V2-Flash @ a1a537e9 | 27 KB | - |
| 2026-09-05 | kimi_linear | #48250 | 107 | 2054 | moonshotai/Kimi-Linear-48B-A3B-Instruct @ e1df551a | 41 KB | fla (guarded) |
| 2026-01-21 | solar_open | #43244 | 65 | 1354 | upstage/Solar-Open-100B @ 4ad167d3 | 25 KB | - |
| 2025-07-08 | doge | #35891 | 63 | 2624 | SmallDoge/Doge-320M @ f98f3f9a | 52 KB | - |
| 2025-07-09 | deepseek_v2 | #36400 | 60 | 1913 | deepseek-ai/DeepSeek-V2-Lite @ 604d5664 | 76 KB | flash_attn (guarded) |
| 2024-10-04 | phimoe | #33363 | 58 | 2682 | microsoft/Phi-3.5-MoE-instruct @ a722adb0 | 78 KB | flash_attn (guarded) |
| 2025-06-04 | minimax | #35831 | 55 | 2650 | MiniMaxAI/MiniMax-Text-01-hf @ 4402802a | 73 KB | flash_attn (guarded) |
| 2025-03-28 | deepseek_v3 | #35926 | 54 | 2669 | deepseek-ai/DeepSeek-V3 @ e815299b | 73 KB | flash_attn (guarded) |
| 2026-06-23 | minicpm3 | #41116 | 48 | 1319 | openbmb/MiniCPM3-4B @ d6b14dda | 70 KB | flash_attn (guarded) |
| 2026-05-07 | hyperclovax | #44956 | 47 | 1148 | naver-hyperclovax/HyperCLOVAX-SEED-Think-14B @ ddcb423f | 41 KB | - |
| 2026-07-23 | axk1 | #46867 | 46 | 1350 | skt/A.X-K1 @ 5c7dc16b | 73 KB | flash_attn (guarded) |
| 2025-08-22 | hunyuan_v1_moe | #39606 | 46 | 2342 | tencent/Hunyuan-A13B-Instruct @ 290ddb9a | 76 KB | flash_attn (guarded) |
| 2026-11-05 | lfm3 | #50322 | 40 | 1515 | LiquidAI/LFM3-1.7B @ 0dc4268b | 41 KB | - |
| 2026-10-14 | bailing_hybrid | #49446 | 26 | 2020 | inclusionAI/Ling-3.0-Flash @ fcc60a52 | 71 KB | fla (guarded) |
| 2025-07-21 | ernie4_5 | #39228 | 24 | 2956 | baidu/ERNIE-4.5-0.3B-PT @ 6f310457 | 36 KB | - |
| 2025-07-21 | ernie4_5_moe | #39228 | 24 | 2956 | baidu/ERNIE-4.5-21B-A3B-PT @ 25a64672 | 58 KB | - |
| 2025-09-17 | longcat_flash | #40730 | 21 | 1938 | meituan-longcat/LongCat-Flash-Chat @ 426032a1 | 26 KB | - |
| 2026-03-03 | nemotron_h | #44390 | 20 | 3330 | nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 @ 5a48de7e | 81 KB | causal_conv1d,mamba_ssm (guarded) |
| 2024-10-18 | glm | #33823 | 12 | 2975 | THUDM/glm-4-9b-chat @ eb55a443 | 46 KB | flash_attn (guarded) |
| 2025-04-28 | bitnet | #37742 | 6 | 1709 | microsoft/bitnet-b1.58-2B-4T @ 3f27a63a | 0 KB | - |
| 2026-11-12 | internlm3 | #50578 | 3 | 271 | internlm/internlm3-8b-instruct @ 28c99415 | 55 KB | - |
| 2026-11-12 | iquestcoder | #50579 | 1 | 274 | IQuestLab/IQuest-Coder-V1-40B-Instruct @ 265a7cba | 43 KB | - |
| 2026-05-18 | hrm_text | #46025 | 0 | 1741 | sapientinc/HRM-Text-1B @ 46e49597 | 27 KB | - |
| 2026-04-28 | laguna | #45673 | 0 | 1710 | poolside/laguna-XS.2 @ 06367f75 | 33 KB | - |
