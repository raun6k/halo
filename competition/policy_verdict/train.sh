#!/usr/bin/env bash
# The training behind Apollo on 4x B200: SFT, Offline GRPO from its epoch-1 checkpoint, then the native MXFP4 export.
# Reads rows from the public dataset and the base model from the Hub, installs nothing, uploads nothing, and writes
# outside the repository tree.
#   bash competition/policy_verdict/train.sh          # runs directly via torchrun inside halo:blackwell-1.3.0, or Modal if absent
#   bash competition/policy_verdict/train.sh --modal  # runs on Modal (needs `modal` CLI and secret `huggingface-secret`)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
rows="${ROWS_DIR:-/tmp/apollo-train}"
out="${OUT_DIR:-/tmp/apollo-train-runs}"
dataset="https://huggingface.co/datasets/raun4k/apollo-train/resolve/main"
launch="$here/modal_sft.py"

use_modal=0
if [ "${1:-}" = "--modal" ] || ! command -v torchrun >/dev/null 2>&1; then
  use_modal=1
fi

mkdir -p "$rows"
for file in stage_c_v2_sft_train.jsonl stage_d_v2_grpo_verif.jsonl; do
  if [ ! -s "$rows/$file" ]; then
    curl -fsSL "$dataset/$file" -o "$rows/$file.part"
    mv "$rows/$file.part" "$rows/$file"
  fi
done

if [ "$use_modal" -eq 1 ]; then
  # Two epochs, 311 steps each. The GRPO config starts from /mnt/halo/runs/stage-c-v2/checkpoints/checkpoint-311.
  modal run "$launch::train" --method sft_v2 --run stage-c-v2 \
    --rows "$rows/stage_c_v2_sft_train.jsonl" --test-rows 250
  modal run "$launch::train" --method offline_grpo --run stage-d-v2-verif \
    --rows "$rows/stage_d_v2_grpo_verif.jsonl" --overrides eval_strategy=no,save_strategy=epoch,logging_steps=10
  modal run "$launch::quantize" --src-run stage-d-v2-verif --dst-run stage-d-v2-verif-mxfp4 --step 220
  exit 0
fi

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python3 - "$here" "$rows" "$out" << 'PY'
import json, random, sys
from pathlib import Path
import yaml
from datasets import DatasetDict, load_dataset

here, rows_dir, out_dir = map(Path, sys.argv[1:4])
grpo_cols = ["prompt", "completions", "rewards", "reasoning_effort"]

def split_by_group(rows: list[dict], test_rows: int, seed: int = 42) -> tuple[list[int], list[int]]:
    if test_rows <= 0:
        return list(range(len(rows))), list(range(min(2, len(rows))))
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(str(row.get("item_id") or row.get("id") or i), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    train_idx, test_idx = [], []
    for k in keys:
        (test_idx if len(test_idx) < test_rows else train_idx).extend(groups[k])
    return sorted(train_idx), sorted(test_idx)

def prepare(name: str, src: Path, cfg_name: str, test_rows: int, select_cols: list[str] | None, overrides: dict) -> None:
    run = out_dir / name
    run.mkdir(parents=True, exist_ok=True)
    raw = [json.loads(line) for line in src.read_text(encoding="utf-8").split("\n") if line]
    train_idx, test_idx = split_by_group(raw, test_rows, seed=42)
    ds = load_dataset("json", data_files=str(src), split="train")
    if select_cols:
        ds = ds.select_columns(select_cols)
    DatasetDict({"train": ds.select(train_idx), "test": ds.select(test_idx)}).save_to_disk(str(run / "dataset"))
    cfg = yaml.safe_load((here / "configs" / cfg_name).read_text(encoding="utf-8"))
    cfg["dataset"] = str(run / "dataset")
    cfg["output_dir"] = str(run / "checkpoints")
    cfg.update(overrides)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

prepare("stage-c-v2", rows_dir / "stage_c_v2_sft_train.jsonl", "stage-c-v2-sft.yaml", 250, None, {})
prepare(
    "stage-d-v2-verif",
    rows_dir / "stage_d_v2_grpo_verif.jsonl",
    "stage-d-offline-grpo.yaml",
    0,
    grpo_cols,
    {
        "model_name_or_path": str(out_dir / "stage-c-v2/checkpoints/checkpoint-311"),
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "logging_steps": 10,
    },
)
PY

cd "$root"
torchrun --nproc_per_node=4 scripts/training/sft.py "$out/stage-c-v2/config.yaml"
torchrun --nproc_per_node=4 scripts/training/grpo/offline.py "$out/stage-d-v2-verif/config.yaml"
python3 "$here/quantize_mxfp4.py" \
  --input-dir "$out/stage-d-v2-verif/checkpoints/checkpoint-220" \
  --output-dir "$out/stage-d-v2-verif-mxfp4/checkpoint-220"
