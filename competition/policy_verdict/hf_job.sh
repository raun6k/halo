#!/usr/bin/env bash
# From this machine: upload this folder's code, the harmony template and the named run directories to the HF
# bucket in $HF_BUCKET (<user>/<bucket>), run serve.sh in an HF job with the bucket mounted at /data, wait for it,
# and download the named output directory. MODEL picks the model to serve (default the base); the job gets the local
# HF token, so a private checkpoint repo loads. Run directories are given relative to runs/, and are /data/runs/<dir>
# inside the job. Usage:
#   HF_BUCKET=<user>/<bucket> bash hf_job.sh <flavor> <timeout> <inputs,...> <output dir> '<command>'
set -euo pipefail

: "${HF_BUCKET:?set HF_BUCKET to the private bucket the jobs read and write, <user>/<bucket>}"
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
flavor="$1" timeout="$2" inputs="$3" output="$4"
shift 4
[ $# -eq 1 ] || { echo "give the command as one quoted string" >&2; exit 2; }
bucket="hf://buckets/$HF_BUCKET"
# `--secrets HF_TOKEN` reads the value from the environment; fall back to the saved sign-in.
token_file="${HF_HOME:-$HOME/.cache/huggingface}/token"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$token_file" ]; then
  HF_TOKEN="$(cat "$token_file")"
fi
export HF_TOKEN
image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
model="${MODEL:-openai/gpt-oss-safeguard-20b}"
rev_env=()
if [ -n "${MODEL_REVISION:-}" ]; then
  rev_env=(-e "MODEL_REVISION=$MODEL_REVISION")
fi

hf buckets sync "$here" "$bucket/code/competition/policy_verdict" --include '*.py' --include '*.sh' --exclude 'runs/*' --exclude '__pycache__/*' -q
hf buckets cp "$root/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" "$bucket/code/jinja-templates/gpt-oss/gpt-oss-harmony.jinja" -q
# The checkout's Halo, for the eval client (eval_env.py and the policy_verdict environment); the server never imports it.
for d in halo scripts; do
  hf buckets sync "$root/$d" "$bucket/code/$d" --include '*.py' --exclude '__pycache__/*' -q
done
IFS=',' read -ra dirs <<< "$inputs"
for d in "${dirs[@]}"; do
  [ -n "$d" ] && hf buckets sync "$here/runs/$d" "$bucket/runs/$d" --include '*.jsonl' -q
done

job=$(hf jobs run --detach --flavor "$flavor" --timeout "$timeout" --secrets HF_TOKEN \
  "${rev_env[@]}" \
  -v "$bucket:/data" "$image" -- \
  bash /data/code/competition/policy_verdict/serve.sh "$model" "$1" | grep -o 'id=[0-9a-f]*' | head -1 | cut -d= -f2)
echo "job $job: https://huggingface.co/jobs/${HF_BUCKET%%/*}/$job"
hf jobs logs --follow "$job" || true
# The log stream can end while the job still reports RUNNING; wait for a final stage before reading its output.
while :; do
  stage=$(hf jobs inspect "$job" | grep -o "'stage': '[A-Z]*'" | head -1 | cut -d"'" -f4)
  case "$stage" in RUNNING|SCHEDULING|"") sleep 10 ;; *) break ;; esac
done
mkdir -p "$here/runs/$output"
hf buckets sync "$bucket/runs/$output" "$here/runs/$output" -q
echo "job $job: $stage"
[ "$stage" = COMPLETED ]
