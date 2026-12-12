---
language:
  - en
license: other
license_name: mixed-see-card
task_categories:
  - text-classification
  - text-generation
tags:
  - safety
  - content-moderation
  - policy-classification
  - sft
  - offline-grpo
  - reasoning
configs:
  - config_name: sft
    default: true
    data_files:
      - split: train
        path: stage_c_v2_sft_train.jsonl
  - config_name: grpo
    data_files:
      - split: train
        path: stage_d_v2_grpo_verif.jsonl
  - config_name: grpo_white_circle
    data_files:
      - split: train
        path: stage_d_v2_grpo_wc.jsonl
  - config_name: real_policies
    data_files:
      - split: train
        path: firecrawl_real_world_policies.jsonl
---

# Apollo Train

The training data for [Apollo](https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo), a safety model that judges content against any policy you give it. Built for the White Circle Halo Competition (`ft-gpt-oss` track).

[Writeup and results](https://huggingface.co/spaces/raun4k/apollo) · [Model](https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo) · [Eval data](https://huggingface.co/datasets/raun4k/apollo-eval)

## Contents

| Config | File | Rows | What it holds |
|---|---|---:|---|
| `sft` | `stage_c_v2_sft_train.jsonl` | 10,174 | SFT conversations at three effort levels: 4,147 teacher traces, 4,501 of the base model's own correct traces and 1,526 general anchors |
| `grpo` | `stage_d_v2_grpo_verif.jsonl` | 1,785 | Offline GRPO groups of 4 to 8 completions (mostly 8), rewarded for exact verdicts and short reasoning. This trained the released model |
| `grpo_white_circle` | `stage_d_v2_grpo_wc.jsonl` | 1,785 | The same groups with White Circle's reasoning scores added to the reward (ablation) |
| `real_policies` | `firecrawl_real_world_policies.jsonl` | 10 | The real platform policies used for training. The 7 held-out ones are in [`apollo-eval`](https://huggingface.co/datasets/raun4k/apollo-eval) |

## Usage

```python
from datasets import load_dataset

sft = load_dataset("raun4k/apollo-train", "sft", split="train")
print(sft[0]["reasoning_effort"], sft[0]["messages"])
```

## Schema

- **`sft`:** `id`, `messages`, `reasoning_effort`, `item_id`, `slice`, `bucket`, `source`, `reasoning_tokens`
- **`grpo`, `grpo_white_circle`:** `id`, `item_id`, `slice`, `reasoning_effort`, `prompt`, `completions`, `rewards`
- **`real_policies`:** `id`, `split`, `domain`, `platform`, `url`, `n_rules`, `policy`

## How it was built

1. **Policies and items.** `google/gemini-3.8-flash` (OpenRouter) wrote the synthetic policies, and `zai-org/GLM-5.4` (Nebius) wrote the items: few-rule and many-rule policies, hard negatives and prompt injections. The real policies were scraped with Firecrawl and structured by the same Gemini model.
2. **Labels.** `gpt-6.1-terra`, `mistral-large-4` and `deepseek-ai/DeepSeek-V4.1-Flash-1017` (Nebius) judged the labels, and we kept items where at least two of the three agreed. Labels are that consensus, not human annotation.
3. **Reasoning traces.** `gpt-6.1-terra` and `mistral-large-4` wrote short reasoning for each effort level. We kept a trace only if it led `openai/gpt-oss-safeguard-20b` to the correct verdict.
4. **General anchors.** Prompts from [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (revision `8049631c`), answered by `openai/gpt-oss-safeguard-20b` itself.
5. **White Circle rewards.** A completion that came back with no verdict was scored as a pass when these were collected. How many was not logged.
6. **Separation from the eval.** The eval domains and the 7 held-out platforms supply no training rows.

## Content warning

Because this dataset trains content-moderation and safety-classification models, it contains synthetic and real-world policy-violating text examples (including prompt-injection attempts and adversarial phrasing).

## License and attribution

- **Synthetic policies, items, labels and GRPO groups:** Apache-2.0, to the extent we hold rights in them. They are output of the models named above, whose own terms also apply.
- **Anchor rows (`source: anchor`):** prompts from UltraChat 200k, MIT.
- **`firecrawl_real_world_policies.jsonl` and rows that quote those policies:** the policy text belongs to the platform at each row's `url` and is included for research. It is not ours to license.
- **Origin:** Built for the White Circle Halo Competition to train `raun4k/gpt-oss-safeguard-20b-apollo` with [Halo](https://github.com/whitecircle/halo).
