#!/usr/bin/env bash
# Inside a job on the Halo vLLM image: serve a model with the project's shared settings (harmony template, gpt-oss
# reasoning parser, sinks on, no tool parser), wait until it answers, run one command of this folder against it,
# then stop the server. The command runs in this folder through bash, so it can chain steps; its exit code is the
# job's. Usage: bash serve.sh <model> '<command>'
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
model="$1"
shift
export SERVED_MODEL="$model"
rev_args=()
if [ -n "${MODEL_REVISION:-}" ]; then
  rev_args=(--revision "$MODEL_REVISION")
fi

VLLM_SERVER_DEV_MODE=0 vllm serve "$model" \
  "${rev_args[@]}" \
  --port 8000 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --chat-template "$root/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT

for _ in $(seq 360); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$server" 2>/dev/null; then
    echo "vllm serve exited before it answered /health" >&2
    exit 1
  fi
  sleep 5
done
python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)"

cd "$here"
bash -c "$1"
