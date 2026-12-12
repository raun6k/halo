#!/usr/bin/env bash
# Inside a serving job (serve.sh's command, run in this folder): the policy_verdict eval of the served model on one
# eval set at each effort level and seed, then its metrics. A trajectory file already in the output folder is kept,
# so a job cut off by its timeout resumes where it stopped. Usage:
#   bash eval_job.sh <eval.jsonl> <output dir> [efforts] [seeds]
#
# eval_client.py sends the requests and needs only Python. HALO_EVAL_ENV=1 runs the same eval through Halo's
# eval_env.py instead, the route the published numbers were measured on; it installs Halo's libraries into a venv.
set -euo pipefail

data="$1" out="$2"
efforts="${3:-low,medium,high}" seeds="${4:-0,1,2}"
here="$(pwd)"
root="$(cd "$here/../.." && pwd)"
venv=/tmp/eval-venv
[ -z "${HALO_EVAL_ENV:-}" ] || bash "$here/eval_deps.sh" "$venv"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out/traj"

IFS=',' read -ra effort_list <<< "$efforts"
IFS=',' read -ra seed_list <<< "$seeds"
for effort in "${effort_list[@]}"; do
  for seed in "${seed_list[@]}"; do
    traj="$out/traj/$effort-s$seed.jsonl"
    [ -s "$traj" ] && { echo "kept $traj"; continue; }
    if [ -n "${HALO_EVAL_ENV:-}" ]; then
      PYTHONPATH="$root:$here" "$venv/bin/python" eval_policy_verdict.py --env_type policy_verdict \
        --dataset "$data" --split test \
        --prompt_field content --answer_field violation \
        --context_fields policy violated_rules slice \
        --group_by slice \
        --env_kwargs "{\"reasoning_effort\": \"$effort\"}" \
        --base_url http://localhost:8000/v1 --model "$SERVED_MODEL" \
        --temperature 1.0 --top_p 1.0 --max_tokens 16384 --request_timeout 1800 \
        --num_examples 0 --max_workers 256 --seed "$seed" --save_reasoning \
        --save_trajectories "$traj.part"
    else
      python3 eval_client.py --suite policy_verdict --data "$data" --out "$traj.part" --effort "$effort" --seed "$seed"
    fi
    mv "$traj.part" "$traj"
  done
done
python3 eval_metrics.py summarize --data "$data" --traj-dir "$out/traj" --out "$out/summary.json"
