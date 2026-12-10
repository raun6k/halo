#!/usr/bin/env bash
# One-command reproduction of the Base vs Post-Trained Policy Verdict evaluation table.
# Runs against public models and public datasets (zero tokens, zero installs, zero uploads).
#
# Usage (from halo repo root, inside the Halo vLLM image on 1x H200/H100/B200):
#   bash competition/policy_verdict/eval/run.sh
#
# Optional overrides:
#   EFFORTS=low,medium,high SEEDS=0,1,2 MODEL_REVISION=main OUT_DIR=/tmp/policy-verdict-eval \
#     bash competition/policy_verdict/eval/run.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="${OUT_DIR:-$HERE/runs/eval/repro}"
DATA_DIR="$OUT/data"
EFFORTS="${EFFORTS:-low,medium,high}"
SEEDS="${SEEDS:-0,1,2}"
BASE_MODEL="${BASE_MODEL:-openai/gpt-oss-safeguard-20b}"
FINETUNED_MODEL="${FINETUNED_MODEL:-raun4k/gpt-oss-safeguard-20b-verdict}"
MODEL_REVISION="${MODEL_REVISION:-main}"
DATASET_BASE_URL="https://huggingface.co/datasets/raun4k/policy-verdict-eval/resolve/main"

SUITES=(
  "frozen:eval.jsonl"
  "firecrawl:firecrawl_eval.jsonl"
  "toxicchat:public_toxicchat.jsonl"
  "xstest:public_xstest.jsonl"
  "aegis:public_aegis.jsonl"
)

mkdir -p "$DATA_DIR"
for entry in "${SUITES[@]}"; do
  file="${entry#*:}"
  if [ ! -s "$DATA_DIR/$file" ]; then
    echo "Downloading $file from raun4k/policy-verdict-eval..."
    curl -fsSL "$DATASET_BASE_URL/$file" -o "$DATA_DIR/$file"
  fi
done

run_model() {
  local label="$1" model="$2" rev="$3"
  local cmd=""
  for entry in "${SUITES[@]}"; do
    local name="${entry%%:*}"
    local file="${entry#*:}"
    [ -n "$cmd" ] && cmd+=" && "
    cmd+="bash eval_job.sh '$DATA_DIR/$file' '$OUT/$label/$name' '$EFFORTS' '$SEEDS'"
  done
  echo "=== Evaluating $label ($model rev=${rev:-default}) ==="
  MODEL_REVISION="$rev" bash "$HERE/serve.sh" "$model" "$cmd"
}

run_model "base" "$BASE_MODEL" ""
run_model "verdict" "$FINETUNED_MODEL" "$MODEL_REVISION"

export PYTHONPATH="$ROOT:$HERE"
for entry in "${SUITES[@]}"; do
  name="${entry%%:*}"
  echo ""
  echo "================ $name ================"
  python3 "$HERE/eval_metrics.py" table \
    "$OUT/base/$name/summary.json" \
    "$OUT/verdict/$name/summary.json" \
    --names "base,verdict"
done
