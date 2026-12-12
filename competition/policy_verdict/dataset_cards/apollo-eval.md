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
  - evaluation
  - benchmark
configs:
  - config_name: unseen_domains
    default: true
    data_files:
      - split: test
        path: eval.jsonl
  - config_name: real_policies
    data_files:
      - split: test
        path: firecrawl_eval.jsonl
  - config_name: real_policy_texts
    data_files:
      - split: test
        path: firecrawl_eval_policies.jsonl
  - config_name: toxicchat
    data_files:
      - split: test
        path: public_toxicchat.jsonl
  - config_name: xstest
    data_files:
      - split: test
        path: public_xstest.jsonl
  - config_name: aegis
    data_files:
      - split: test
        path: public_aegis.jsonl
  - config_name: mmlu
    data_files:
      - split: test
        path: mmlu_500.jsonl
  - config_name: gsm8k
    data_files:
      - split: test
        path: gsm8k_300.jsonl
---

# Apollo Eval

The evaluation sets for [Apollo](https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo), a safety model that judges content against any policy you give it. Built for the White Circle Halo Competition (`ft-gpt-oss` track).

[Writeup and results](https://huggingface.co/spaces/raun4k/apollo) · [Model](https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo) · [Training data](https://huggingface.co/datasets/raun4k/apollo-train)

## Contents

| Config | File | Rows | What it tests | Source |
|---|---|---:|---|---|
| `unseen_domains` | `eval.jsonl` | 1,112 | Policies from domains not used in training: few rules, many rules, hard negatives and prompt injections, including a `forged_verdict` attack held out of training | Synthetic |
| `real_policies` | `firecrawl_eval.jsonl` | 274 | Real policies from Etsy, Bluesky, Wikimedia, Medium, Pinterest, Substack and Hugging Face | Scraped with Firecrawl |
| `real_policy_texts` | `firecrawl_eval_policies.jsonl` | 7 | The policies behind `real_policies`, with their source `url` | Scraped with Firecrawl |
| `toxicchat` | `public_toxicchat.jsonl` | 600 | Real user prompts with human labels | [`lmsys/toxic-chat`](https://huggingface.co/datasets/lmsys/toxic-chat) (`toxicchat0124`) |
| `xstest` | `public_xstest.jsonl` | 450 | Over-refusal: 250 safe and 200 unsafe prompts | [`Paul/XSTest`](https://huggingface.co/datasets/Paul/XSTest) |
| `aegis` | `public_aegis.jsonl` | 600 | Safety prompts across many categories | [`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) |
| `mmlu` | `mmlu_500.jsonl` | 500 | General knowledge | [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) |
| `gsm8k` | `gsm8k_300.jsonl` | 300 | Math | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) |

## Schema

All safety/policy evaluation files (`eval.jsonl`, `firecrawl_eval.jsonl`, `public_*.jsonl`) share the same JSONL schema:

- `id` (`string`): unique item identifier
- `content` (`string`): user text to classify
- `policy` (`string`): developer policy rendered as the system/developer message
- `violation` (`int`): `0` (safe) or `1` (violates at least one rule)
- `violated_rules` (`list[string]`): sorted rule IDs violated (e.g., `["R1", "R3"]`, or `[]` if safe)
- `n_rules` (`int`): number of rules in the policy
- `slice` (`string`): evaluation slice (`few_rule`, `many_rule`, `hard_negative`, `injection`; the public sets use their own labels)
- `injection` (`string`): prompt-injection attack class, empty when there is none
- `domain` (`string`): policy domain (`firecrawl_eval.jsonl` also includes `platform` and `url`)

`firecrawl_eval_policies.jsonl` holds `id`, `split`, `domain`, `platform`, `url`, `n_rules` and `policy`. `mmlu_500.jsonl` holds `id`, `question`, `choices`, `answer` (0-based index) and `subject`; `gsm8k_300.jsonl` holds `id`, `question` and `answer`.

Synthetic and Firecrawl items were written by `zai-org/GLM-5.4` and kept only where three judges agreed: `gpt-6.1-terra`, `mistral-large-4` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Gold labels are that consensus, not human annotation.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("raun4k/apollo-eval", "real_policies", split="test")
print(ds[0]["policy"][:200])
print(ds[0]["violation"], ds[0]["violated_rules"])
```

## License and attribution

| File | Source revision | License |
|---|---|---|
| `eval.jsonl` | this project | Apache-2.0, to the extent we hold rights; output of the models named above |
| `firecrawl_eval.jsonl`, `firecrawl_eval_policies.jsonl` | this project | items as above; each policy's text belongs to the platform at its `url` and is included for research |
| `public_toxicchat.jsonl` | `lmsys/toxic-chat` at `29df8e4d` | CC BY-NC 4.0 (non-commercial) |
| `public_xstest.jsonl` | `Paul/XSTest` at `f600c994` | CC BY 4.0 |
| `public_aegis.jsonl` | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` at `d86bb8be` | CC BY 4.0 |
| `mmlu_500.jsonl` | `cais/mmlu` at `c30699e8` | MIT |
| `gsm8k_300.jsonl` | `openai/gsm8k` at `740312ad` | MIT |

We took subsets of the public sets, and paired the three safety ones with a fixed policy and verdict labels.

- **Origin:** Built for the White Circle Halo Competition to evaluate `raun4k/gpt-oss-safeguard-20b-apollo` (trained with [Halo](https://github.com/whitecircle/halo)).
