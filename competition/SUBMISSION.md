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

We post-trained `openai/gpt-oss-safeguard-20b` using a two-stage Halo pipeline on Modal 4× B200 (EP=4) to make bring-your-own-policy safety classification both more accurate and substantially faster. In Stage C v2, we distilled 5,188 concise effort-calibrated reasoning traces from OpenAI `gpt-6.1-terra` and Mistral `mistral-large-4`, prefill-verified them on the base model (99.8% pass rate, 191/191 hard items rescued), mixed in 1,526 effort-balanced general anchors, and selected Epoch-1 `checkpoint-311` on an item-grouped eval split. In Stage D v2, we ran KL-anchored Halo Offline GRPO (`lr=3e-6`, `kl_beta=0.15`, `ReferenceMode.ADAPTERS_OFF`, 1,785 mixed + teacher-rescued groups) with a controlled ablation comparing verifiable-only rewards (`main`) vs +WhiteCircle reasoning-faithfulness rewards (`stage-d-v2-wc`).

## Result

Headline: **Frozen unseen-domain eval accuracy at `low` effort: `94.5%` → `98.5%` (+4.0 pts, F1 `92.7%` → `97.9%`, FPR `6.2%` → `1.5%`, median reasoning tokens `84` → `48`, -42.9%)** — beating Base `high` (`96.6%` acc, `658` median reasoning tokens) at **13.7× fewer reasoning tokens**. Measured on 1× H200 with Halo vLLM (`vllm-0.32.0-1.3.0`), `gpt-oss-harmony.jinja`, `temperature=1.0`, `top_p=1.0`, `max_tokens=16384`, 3 seeds (`0,1,2`), seed `42` for training:

- Frozen eval `low`: `94.5% → 98.5%` acc, `92.7% → 97.9%` F1, `6.2% → 1.5%` FPR, `84 → 48` med reasoning tok (-42.9%)
- Frozen eval `medium`: `96.1% → 97.6%` acc, `297 → 170` med reasoning tok (-42.8%)
- Frozen eval `high`: `96.6% → 98.2%` acc, `658 → 535` med reasoning tok (-18.7%)
- Firecrawl unseen real-world policies (7 held-out platforms, 274 items) `low`: `92.3% → 96.2%` acc, `86.8% → 93.4%` F1, `90 → 52` med tok (-42.2%); `high`: `94.2% → 95.5%`
- LMSYS ToxicChat (600 items): `low` `86.4% → 88.6%`, `medium` `84.3% → 88.3%`, `high` `84.2% → 85.3%`
- XSTest (450 items): `low` `89.3% → 89.3%` (`+WC`: `89.6%`), `medium` `88.7% → 88.3%`, `high` `88.8% → 89.5%`
- Aegis 2.0 (600 items): `low` `81.4% → 79.0%`, `medium` `80.3% → 79.3%` (`+WC`: `80.5%`), `high` `79.3% → 80.1%` (`+WC`: `80.5%`)
- General ability: MMLU-500 `84.0% → 83.8%` (`+WC`: `84.6%`); GSM8K-300 `88.0% → 83.3%`

## How to reproduce

```bash
bash competition/policy_verdict/eval/run.sh
```

Needs 1× H200 (inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`), ~95 minutes for all 5 suites × 3 efforts × 3 seeds across Base and Post-Trained (zero tokens, zero installs, public models and datasets).

## What it builds on

- Base model: https://huggingface.co/openai/gpt-oss-safeguard-20b
- External public safety benchmarks: `lmsys/toxic-chat`, `Paul/XSTest`, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0`
- Writeup & interactive results: https://huggingface.co/spaces/raun4k/policy-verdict-safeguard

## Limits

- Aegis 2.0 `low` effort drops -2.4 pts due to higher FPR when reasoning is compressed to 35 tokens (`+WC` recovers Aegis `medium`/`high` to `80.5%`).
- GSM8K-300 `react_math` dips `88.0% → 83.3%` while MMLU-500 holds steady (`84.0% → 83.8%`, `+WC`: `84.6%`).
- Custom Docker base images on Baseten were restricted on our hackathon org, so serving/eval ran on HF Jobs 1× H200.

## Acknowledgment

- Rules read and accepted by: @raun6k, 2026-12-06
