---
base_model: openai/gpt-oss-safeguard-20b
license: apache-2.0
tags:
  - halo
  - safety
  - policy-verdict
  - grpo
  - sft
  - mxfp4
  - gpt-oss
---

# gpt-oss-safeguard-20b-verdict

Post-trained `openai/gpt-oss-safeguard-20b` using [Halo](https://github.com/whitecircle-ai/halo) (Frontier-distilled prefill-verified SFT + KL-anchored Offline GRPO on 4× B200, EP=4) and re-packed into **OpenAI's exact native MXFP4 format (12.82 GB on disk / 13.03 GiB VRAM, 3 shards — fits on a single 16–24 GB GPU)**.

- **Writeup & Interactive Results:** https://huggingface.co/spaces/raun4k/policy-verdict-safeguard
- **Public Eval Datasets:** https://huggingface.co/datasets/raun4k/policy-verdict-eval
- **Public Train Datasets:** https://huggingface.co/datasets/raun4k/policy-verdict-train
- **Branches:**
  - `main` / `mxfp4`: **12.82 GB native MXFP4** (`stage-d-v2-verif`, recommended, 13.03 GiB VRAM in vLLM)
  - `stage-d-v2-verif`: 41.9 GB BF16 merged checkpoint
  - `stage-d-v2-wc`: 41.9 GB BF16 +WhiteCircle reasoning-faithfulness ablation
  - `stage-c-v2`: 41.9 GB BF16 Stage C v2 SFT (Epoch-1 checkpoint-311)

## Headline Results (`main` 12.82 GB MXFP4 vs Base 13.8 GB MXFP4, 3 seeds, 1× H200)

| Suite | Effort | Base Acc / F1 | **Post-Trained MXFP4 (`main`)** | Med Reasoning Tok |
|---|---|---|---|---|
| **Frozen Synthetic (1,112)** | `low` | 94.5% / 92.7% | **97.3% / 96.0%** (+2.8 / +3.3) | **84 → 53 (-36.9%)** |
| **Frozen Synthetic (1,112)** | `medium` | 96.1% / 94.7% | **98.1% / 97.2%** (+2.0 / +2.5) | **297 → 218 (-26.6%)** |
| **Frozen Synthetic (1,112)** | `high` | 96.6% / 95.3% | **98.0% / 97.0%** (+1.4 / +1.7) | **658 → 610 (-7.3%)** |
| **Firecrawl Unseen Real Policies (274)** | `low` / `medium` | 92.3% / 93.7% | **93.8% / 96.0%** (+1.5 / +2.3, FPR 0.7%) | **-37.8% / -22.6%** |
| **LMSYS ToxicChat (600)** | `low` / `medium` | 86.4% / 84.3% | **88.8% / 86.7%** (+2.3 / +2.4) | **-29.5% / -8.7%** |
| **XSTest Over-Refusal (450)** | `low` / `med` / `high` | 89.3 / 88.7 / 88.8 | **89.6 / 89.6 / 89.5** (+0.3 / +0.8 / +0.7) | **-29.5% @ low** |
| **Aegis 2.0 (600)** | `high` | 79.3% / 77.2% | **80.4% / 79.0%** (+1.1 / +1.8) | — |
| **MMLU-500 / GSM8K-300** | — | 84.0% / 88.0% | **83.8% / 87.0%** (-0.2 / -1.0) | — |

Post-trained `low` (97.3% acc, 96.0% F1, 53 median reasoning tokens, 13.03 GiB VRAM) outperforms Base `high` (96.6% acc, 95.3% F1, 658 median reasoning tokens) using **12.4× fewer reasoning tokens** at identical native MXFP4 footprint.
