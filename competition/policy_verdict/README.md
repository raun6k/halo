# Policy-Verdict Safeguard 20B (`ft-gpt-oss`)

Post-training [`openai/gpt-oss-safeguard-20b`](https://huggingface.co/openai/gpt-oss-safeguard-20b) with **Halo** for the **White Circle Halo Competition** (`ft-gpt-oss` track):

1. **Stage C v2 (SFT):** Frontier-distilled, prefill-verified effort-conditioned SFT on Modal 4× B200 (EP=4).
2. **Stage D v2 (Offline GRPO):** KL-anchored Halo Offline GRPO (`kl_beta=0.15`, `ReferenceMode.ADAPTERS_OFF`) with a controlled verifiable-only vs. +WhiteCircle reasoning-faithfulness ablation.
3. **Native MXFP4 Export:** Exact re-quantization back to OpenAI's native `gpt_oss_mxfp4` format (`13.77 GB` on disk / `13.03 GiB` VRAM in vLLM).

- **Model:** https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo
- **Train dataset:** https://huggingface.co/datasets/raun4k/apollo-train
- **Eval datasets:** https://huggingface.co/datasets/raun4k/apollo-eval
- **Writeup & interactive results:** https://huggingface.co/spaces/raun4k/apollo

## Quick Reproduction (One-Command Eval)

From the Halo repo root inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on 1× H200. It scores Base and Apollo on all 7 suites from public models and datasets, needs no token, installs and uploads nothing, and writes to `/tmp/policy-verdict-eval`:

```bash
bash competition/policy_verdict/eval/run.sh
```

One model, or one suite at one effort and seed:

```bash
SUITES=frozen EFFORTS=low SEEDS=0 bash competition/policy_verdict/eval/run.sh raun4k/gpt-oss-safeguard-20b-apollo
```

The published numbers were measured through Halo's `eval_env.py`. `eval_client.py` sends the same requests and grades them the same way on Python's standard library alone, because importing Halo's eval inside the vLLM image needs extra packages. It runs no tools; no published MMLU or GSM8K run called one. `HALO_EVAL_ENV=1` runs the five safety suites through Halo's environment instead, which does install packages.

## Training

On Modal 4× B200 (EP=4), from the public training set:

```bash
bash competition/policy_verdict/train.sh
```

It runs the SFT (9,923 rows, 251 held out by item), Offline GRPO from the epoch-1 checkpoint, and the MXFP4 export. It needs the `modal` CLI signed in and a Modal secret `huggingface-secret`; the checkpoints stay on your own Modal volume.

## Directory Layout

| Path | Role |
|---|---|
| `eval/run.sh` | One command for the whole eval: Base and Apollo, or one model given as an argument, on all 7 suites. |
| `train.sh` | One command for the whole training run, from the public dataset. |
| `eval/results/` | The result summaries behind every published number: base, Apollo (MXFP4) and both BF16 checkpoints. |
| `eval/whitecircle_audit.json` | WhiteCircle 4-policy reasoning-faithfulness audit results: base, SFT, +WhiteCircle ablation and the published `main`. |
| `eval/whitecircle_audit.py` | Runs that audit on a model's saved frozen-eval trajectories. |
| `configs/stage-c-v2-sft.yaml` | Halo SFT config (`r=64, α=128`, EP=4, FA4, live sinks). |
| `configs/stage-d-offline-grpo.yaml` | Halo Offline GRPO config (`lr=3e-6`, `kl_beta=0.15`, `ADAPTERS_OFF`). |
| `configs/whitecircle-policies.json` | 4 custom WhiteCircle reasoning-faithfulness policy definitions. |
| `modal_sft.py` | Modal launcher for Halo SFT, Offline GRPO, MXFP4 quantization, and HF Hub uploads. |
| `quantize_mxfp4.py` | Exact BF16 → native GPT-OSS MXFP4 converter with roundtrip verification. |
| `verdict.py`, `verdict_env.py` | Policy/verdict schema, deterministic grader, and custom Halo `policy_verdict` eval environment. |
| `eval_client.py`, `eval_job.sh`, `eval_metrics.py`, `serve.sh` | Standard-library eval client, per-suite runner, 3-seed metrics, and vLLM serving wrapper. |
| `eval_policy_verdict.py`, `eval_deps.sh` | The same eval through Halo's `eval_env.py`, with the packages it needs. |
| `build_dataset.py`, `policies.py`, `items.py`, `labels.py`, `splits.py`, `eval_set.py` | Synthetic bring-your-own-policy dataset builder with 3-judge consensus and disjoint domain splits. |
| `firecrawl_policies.py`, `public_benchmarks.py` | Real-world Firecrawl policy scraper/builder and ToxicChat / XSTest / Aegis 2.0 loaders. |
| `distill_traces.py`, `prefill.py`, `traces.py`, `anchors.py`, `sft_rows.py`, `sft_rows_v2.py` | Frontier teacher distillation, base-model prefill verification, general anchors, and SFT row assembly. |
| `profile_base.py`, `offline_grpo_data.py`, `gold_items.py`, `served_model.py`, `client.py`, `hf_job.sh` | Base profiling, `k=8` rollout scoring/group construction, API/vLLM clients, and HF Jobs wrapper. |
| `space/` | The static HTML writeup hosted on HuggingFace Spaces. |
| `dataset_cards/` | HuggingFace cards for `apollo-train` and `apollo-eval`. |
| `trajectories.tar.gz` | Redacted coding-agent session logs (4.75 MB). |
| `MODEL_CARD.md` | HuggingFace model card for `raun4k/gpt-oss-safeguard-20b-apollo`. |
| `tests/` | Unit tests for verdict grading, dataset building, SFT/GRPO data assembly, metrics, and MXFP4 quantization. |
