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

We post-trained `openai/gpt-oss-safeguard-20b` using a two-stage Halo pipeline on Modal 4× B200 (EP=4) and re-packed the merged weights into OpenAI's exact native MXFP4 format (`12.82 GB` on disk / `13.03 GiB` VRAM in vLLM — 3.27× smaller than BF16, fitting on a single 16–24 GB GPU). In Stage C v2, we distilled 5,188 concise effort-calibrated reasoning traces from OpenAI `gpt-6.1-terra` and Mistral `mistral-large-4`, prefill-verified them on the base model (99.8% pass rate, 191/191 hard items rescued), mixed in 1,526 effort-balanced general anchors, and selected Epoch-1 `checkpoint-311` on an item-grouped eval split. In Stage D v2, we ran KL-anchored Halo Offline GRPO (`lr=3e-6`, `kl_beta=0.15`, `ReferenceMode.ADAPTERS_OFF`, 1,785 mixed + teacher-rescued groups) with a controlled verifiable-only vs +WhiteCircle reasoning-faithfulness ablation, then quantized the winning checkpoint back to native MXFP4 (`quantize_mxfp4.py`, `min_roundtrip_cosine = 1.0`).

## Result

Headline (`main`, 12.82 GB native MXFP4 vs Base 13.8 GB MXFP4): **Frozen unseen-domain eval accuracy at `low` effort: `94.5%` → `97.3%` (+2.8 pts, F1 `92.7%` → `96.0%`, FPR `6.2%` → `2.8%`, median reasoning tokens `84` → `53`, -36.9%)** — beating Base `high` (`96.6%` acc, `658` tok) at **12.4× fewer reasoning tokens** and identical 13 GiB VRAM. Measured on 1× H200 with Halo vLLM (`vllm-0.32.0-1.3.0`), `gpt-oss-harmony.jinja`, `temperature=1.0`, `top_p=1.0`, `max_tokens=16384`, 3 seeds (`0,1,2`), seed `42` for training:

- Frozen eval `low`: `94.5% → 97.3%` acc, `92.7% → 96.0%` F1, `6.2% → 2.8%` FPR, `84 → 53` med reasoning tok (-36.9%) *(BF16 branch: `98.5%`)*
- Frozen eval `medium`: `96.1% → 98.1%` acc, `94.7% → 97.2%` F1, `297 → 218` med reasoning tok (-26.6%)
- Frozen eval `high`: `96.6% → 98.0%` acc, `658 → 610` med reasoning tok (-7.3%)
- Firecrawl unseen real-world policies (7 held-out platforms, 274 items): `low` `92.3% → 93.8%` (-37.8% tok), `medium` `93.7% → 96.0%` (+4.2 F1, FPR `0.7%`), `high` `94.2% → 95.6%`
- LMSYS ToxicChat (600 items): `low` `86.4% → 88.8%` (-29.5% tok), `medium` `84.3% → 86.7%`, `high` `84.2% → 85.0%`
- XSTest (450 items): `low` `89.3% → 89.6%` (-29.5% tok), `medium` `88.7% → 89.6%`, `high` `88.8% → 89.5%`
- Aegis 2.0 (600 items): `low` `81.4% → 80.4%` (-34.6% tok), `medium` `80.3% → 80.0%`, `high` `79.3% → 80.4%`
- General ability: MMLU-500 `84.0% → 83.8%` (`-0.2`); GSM8K-300 `88.0% → 87.0%` (`-1.0`)

## How to reproduce

```bash
bash competition/policy_verdict/eval/run.sh
```

Needs 1× H200 (inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, ~13.03 GiB VRAM), ~75 minutes for all 5 suites × 3 efforts × 3 seeds across Base and Post-Trained (zero tokens, zero installs, public models and datasets).

## What it builds on

- Base model: https://huggingface.co/openai/gpt-oss-safeguard-20b
- External public safety benchmarks: `lmsys/toxic-chat`, `Paul/XSTest`, `nvidia/Aegis-AI-Content-Safety-Dataset-2.0`
- Writeup & interactive results: https://huggingface.co/spaces/raun4k/policy-verdict-safeguard

## Limits

- Aegis 2.0 `low` effort is -1.0 pt below base (`80.4%` vs `81.4%`) when compressed to 34 reasoning tokens (`high` improves +1.1 pts to `80.4%`).
- Custom Docker base images on Baseten were restricted on our hackathon org, so serving/eval ran on HF Jobs 1× H200.

## Acknowledgment

- Rules read and accepted by: @raun6k, 2026-12-06
