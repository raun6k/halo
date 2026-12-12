#!/usr/bin/env bash
# Inside a job on the Halo vLLM image: serve a model with the project's shared settings (harmony template, gpt-oss
# reasoning parser, sinks on, no tool parser), wait until it answers, run one command of this folder against it,
# then stop the server and wait until it has gone, so the next model finds the port and the GPU free. The command runs
# in this folder through bash, so it can chain steps; its exit code is the job's.
# Usage: bash serve.sh <model> '<command>'
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
model="$1"
shift
export SERVED_MODEL="$model"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1"
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1"
rev_args=()
if [ -n "${MODEL_REVISION:-}" ]; then
  rev_args=(--revision "$MODEL_REVISION")
fi

healthy() {
  python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null
}
if healthy; then
  echo "another server already answers on port 8000; stop it first, or its model would be scored instead" >&2
  exit 1
fi
command -v vllm >/dev/null || {
  echo "vllm is not on PATH; run inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" >&2
  exit 1
}

VLLM_SERVER_DEV_MODE=0 vllm serve "$model" \
  ${rev_args[@]+"${rev_args[@]}"} \
  --port 8000 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 32768 \
  --enable-prefix-caching \
  --chat-template "$root/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py \
  --reasoning-parser openai_gptoss &
server=$!

stop_server() {
  kill "$server" 2>/dev/null || true
  for _ in $(seq 60); do
    kill -0 "$server" 2>/dev/null || break
    sleep 1
  done
  kill -9 "$server" 2>/dev/null || true
  wait "$server" 2>/dev/null || true
}
trap stop_server EXIT

for _ in $(seq 360); do
  if ! kill -0 "$server" 2>/dev/null; then
    echo "vllm serve exited before it answered /health" >&2
    exit 1
  fi
  healthy && break
  sleep 5
done
healthy || { echo "vllm serve did not answer /health within 30 minutes" >&2; exit 1; }

cd "$here"
bash -c "$1"
