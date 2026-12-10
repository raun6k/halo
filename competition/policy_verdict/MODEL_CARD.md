---
base_model: openai/gpt-oss-safeguard-20b
license: apache-2.0
tags:
  - halo
  - safety
  - policy-verdict
  - grpo
  - sft
  - gpt-oss
---

# gpt-oss-safeguard-20b-verdict

Post-trained `openai/gpt-oss-safeguard-20b` using [Halo](https://github.com/whitecircle-ai/halo) (Frontier-distilled prefill-verified SFT + KL-anchored Offline GRPO on 4× B200, EP=4) for bring-your-own-policy safety classification.

- **Writeup & Interactive Results:** https://huggingface.co/spaces/raun4k/policy-verdict-safeguard
- **Public Eval Datasets:** https://huggingface.co/datasets/raun4k/policy-verdict-eval
- **Public Train Datasets:** https://huggingface.co/datasets/raun4k/policy-verdict-train
- **Branches:** `main` (`stage-d-v2-verif`, primary), `stage-d-v2-wc` (+WhiteCircle reasoning-faithfulness ablation), `stage-c-v2` (SFT Epoch-1 checkpoint)

## Headline Results (3 seeds, 1× H200)

| Suite | Effort | Base Acc / F1 | Post-Trained Acc / F1 | Med Reasoning Tok |
|---|---|---|---|---|
| **Frozen Synthetic (1,112)** | `low` | 94.5% / 92.7% | **98.5% / 97.9%** (+4.0 / +5.2) | **84 → 48 (-42.9%)** |
| **Frozen Synthetic (1,112)** | `medium` | 96.1% / 94.7% | **97.6% / 96.4%** (+1.5 / +1.7) | **297 → 170 (-42.8%)** |
| **Frozen Synthetic (1,112)** | `high` | 96.6% / 95.3% | **98.2% / 97.3%** (+1.6 / +2.0) | **658 → 535 (-18.7%)** |
| **Firecrawl Unseen Real Policies (274)** | `low` | 92.3% / 86.8% | **96.2% / 93.4%** (+3.9 / +6.6) | **90 → 52 (-42.2%)** |
| **LMSYS ToxicChat (600)** | `low` / `medium` | 86.4% / 84.3% | **88.6% / 88.3%** (+2.2 / +4.0) | **-25.0% / -18.3%** |
| **MMLU-500 (`exam_qa`)** | — | 84.0% | **83.8%** (`stage-d-v2-wc`: **84.6%**) | — |

Post-trained `low` (98.5% acc, 97.9% F1, 48 median reasoning tokens) outperforms Base `high` (96.6% acc, 95.3% F1, 658 median reasoning tokens) using **13.7× fewer reasoning tokens**.
