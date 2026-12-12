#!/usr/bin/env bash
# The training behind Apollo on Modal (4x B200): SFT, Offline GRPO from its epoch-1 checkpoint, then the native MXFP4
# export. The rows come from the public dataset and the base model from the Hub, so nothing private is read. Needs the
# `modal` CLI signed in and a Modal secret `huggingface-secret` holding HF_TOKEN. Results stay on your own Modal
# volume `halo-runs`; nothing is uploaded to the Hub.
#   bash competition/policy_verdict/train.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
rows="${ROWS_DIR:-/tmp/apollo-train}"
dataset="https://huggingface.co/datasets/raun4k/apollo-train/resolve/main"
launch="$here/modal_sft.py"

mkdir -p "$rows"
for file in stage_c_v2_sft_train.jsonl stage_d_v2_grpo_verif.jsonl; do
  if [ ! -s "$rows/$file" ]; then
    curl -fsSL "$dataset/$file" -o "$rows/$file.part"
    mv "$rows/$file.part" "$rows/$file"
  fi
done

# Two epochs, 311 steps each. The GRPO config starts from /mnt/halo/runs/stage-c-v2/checkpoints/checkpoint-311.
modal run "$launch::train" --method sft_v2 --run stage-c-v2 \
  --rows "$rows/stage_c_v2_sft_train.jsonl" --test-rows 250
modal run "$launch::train" --method offline_grpo --run stage-d-v2-verif \
  --rows "$rows/stage_d_v2_grpo_verif.jsonl" --overrides eval_strategy=no,save_strategy=epoch,logging_steps=10
modal run "$launch::quantize" --src-run stage-d-v2-verif --dst-run stage-d-v2-verif-mxfp4 --step 220
