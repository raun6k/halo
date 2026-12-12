#!/usr/bin/env bash
# The eval behind every published number: five policy-verdict suites at each effort level and seed, then MMLU-500 and
# GSM8K-300. Run it inside Halo's vLLM image on one H200. It reads public models and datasets, needs no token,
# installs and uploads nothing, and writes to /tmp.
#
#   bash competition/policy_verdict/eval/run.sh                     # the base model and Apollo, then the comparison
#   bash competition/policy_verdict/eval/run.sh <model> [revision]  # one model
#
# Overrides: EFFORTS=low,medium,high SEEDS=0,1,2 OUT_DIR=/tmp/policy-verdict-eval
#            SUITES=frozen,firecrawl,toxicchat,xstest,aegis,mmlu,gsm8k
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${OUT_DIR:-/tmp/policy-verdict-eval}"
EFFORTS="${EFFORTS:-low,medium,high}"
SEEDS="${SEEDS:-0,1,2}"
SUITES="${SUITES:-frozen,firecrawl,toxicchat,xstest,aegis,mmlu,gsm8k}"
BASE_MODEL="openai/gpt-oss-safeguard-20b"
TUNED_MODEL="raun4k/gpt-oss-safeguard-20b-apollo"
DATASET_URL="https://huggingface.co/datasets/raun4k/apollo-eval/resolve/main"
export PYTHONDONTWRITEBYTECODE=1

suite_file() {
  case "$1" in
    frozen) echo eval.jsonl ;;
    firecrawl) echo firecrawl_eval.jsonl ;;
    toxicchat | xstest | aegis) echo "public_$1.jsonl" ;;
    mmlu) echo mmlu_500.jsonl ;;
    gsm8k) echo gsm8k_300.jsonl ;;
    *) echo "unknown suite '$1'" >&2; return 1 ;;
  esac
}

mkdir -p "$OUT/data"
OUT="$(cd "$OUT" && pwd)"
IFS=',' read -ra suites <<< "$SUITES"
for suite in "${suites[@]}"; do
  file="$(suite_file "$suite")"
  if [ ! -s "$OUT/data/$file" ]; then
    curl -fsSL "$DATASET_URL/$file" -o "$OUT/data/$file.part"
    mv "$OUT/data/$file.part" "$OUT/data/$file"
  fi
done

run_model() {
  local label="$1" model="$2" revision="$3" cmd="set -e"
  for suite in "${suites[@]}"; do
    local data="$OUT/data/$(suite_file "$suite")" dir="$OUT/$label/$suite" env=""
    case "$suite" in mmlu) env=exam_qa ;; gsm8k) env=react_math ;; esac
    if [ -n "$env" ]; then
      cmd+="; python3 eval_client.py --suite $env --data '$data' --out '$dir/greedy.jsonl'"
    else
      cmd+="; bash eval_job.sh '$data' '$dir' '$EFFORTS' '$SEEDS'"
    fi
  done
  echo "=== $label: $model ${revision:+at $revision} ==="
  MODEL_REVISION="$revision" bash "$HERE/serve.sh" "$model" "$cmd"
}

if [ $# -gt 0 ]; then
  labels=("${1//\//--}${2:+@$2}")
  run_model "${labels[0]}" "$1" "${2:-}"
else
  labels=(base apollo)
  run_model base "$BASE_MODEL" ""
  run_model apollo "$TUNED_MODEL" main
fi

names="$(IFS=,; echo "${labels[*]}")"
for suite in "${suites[@]}"; do
  files=()
  for label in "${labels[@]}"; do
    case "$suite" in
      mmlu | gsm8k) files+=("$OUT/$label/$suite/greedy.jsonl") ;;
      *) files+=("$OUT/$label/$suite/summary.json") ;;
    esac
  done
  echo
  echo "================ $suite ================"
  case "$suite" in
    mmlu | gsm8k) python3 "$HERE/eval_metrics.py" general "${files[@]}" --names "$names" ;;
    *) python3 "$HERE/eval_metrics.py" table "${files[@]}" --names "$names" ;;
  esac
done
