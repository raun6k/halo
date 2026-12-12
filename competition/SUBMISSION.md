# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-safeguard-20b
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, nebius, openrouter, firecrawl, white-circle
- Team lead: @raun6k
- Branch of the public fork that holds the final code: ft-gpt-oss-safeguard

## What changed and why

We post-trained `openai/gpt-oss-safeguard-20b`, which judges content against any policy it is given, to be more accurate with less reasoning. SFT on 10,174 rows taught it short, verified traces from frontier teachers at each reasoning effort. KL-anchored Offline GRPO on 1,785 groups then rewarded correct verdicts. Both ran in Halo on 4× B200 with expert parallelism. We packed the result back into the base model's native MXFP4 format, so it serves on the same hardware.

## Result

On unseen policy domains at `low` effort, accuracy goes from 94.5% to 97.3%, FPR from 6.2% to 2.8% and median reasoning tokens from 83.8 to 52.7. That beats the base model at `high` effort (96.6%, 657.8 tokens). Measured on 1× H200 in Halo's vLLM image, temperature 1.0, 3 seeds. Base → ours, in %:

| Suite | `low` accuracy, FPR | `medium` accuracy, FPR | `high` accuracy, FPR |
|---|---|---|---|
| Unseen domains | 94.5 → 97.3, 6.2 → 2.8 | 96.1 → 98.1, 3.8 → 1.4 | 96.6 → 98.0, 3.2 → 1.4 |
| Real platform policies | 92.3 → 93.8, 3.5 → 2.4 | 93.7 → 96.0, 2.0 → 0.7 | 94.2 → 95.6, 1.3 → 0.3 |
| ToxicChat | 86.4 → 88.8, 2.2 → 2.7 | 84.3 → 86.7, 1.7 → 1.8 | 84.2 → 85.0, 1.3 → 1.7 |
| XSTest | 89.3 → 89.6, 3.2 → 5.2 | 88.7 → 89.6, 2.9 → 3.9 | 88.8 → 89.5, 3.7 → 3.9 |
| Aegis 2.0 | 81.4 → 80.4, 12.1 → 14.8 | 80.3 → 80.0, 11.6 → 13.7 | 79.3 → 80.4, 10.9 → 12.3 |

MMLU-500 goes from 84.0% to 83.8% and GSM8K-300 from 90.0% to 87.0%. The manifest also holds F1 and reasoning tokens for every row.

## How to reproduce

```bash
bash competition/policy_verdict/eval/run.sh
```

Needs 1× H200 and Halo's `vllm-0.32.0-1.3.0` image. A clean-checkout run of both models on all 7 suites at `EFFORTS=low SEEDS=0` takes 25 minutes; a full single-model 3-effort × 3-seed + MMLU/GSM8K run takes 75 minutes (`run.minutes` is left empty since the full two-model run was not timed in one job).

## What it builds on

The base model, [ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat), [XSTest](https://huggingface.co/datasets/Paul/XSTest), [Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0), [MMLU](https://huggingface.co/datasets/cais/mmlu), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). Writeup: https://huggingface.co/spaces/raun4k/apollo

## Limits

False positives rise on XSTest and Aegis 2.0, and Aegis 2.0 accuracy falls at `low` and `medium`. GSM8K falls 3.0 points. White Circle flags our reasoning more often than the base model's (24 vs 9 of 320). We chose this checkpoint over its ablation on the suites above, not on a separate validation run.

## Acknowledgment

- Rules read and accepted by: @raun6k, 2026-12-06
