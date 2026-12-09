#!/usr/bin/env bash
# Inside a job on the Halo vLLM image: a venv at $1 that sees the image's packages and adds the Halo libraries the
# eval client imports, at Halo's locked versions. The server keeps the image's own Python; torch stays the image's.
set -euo pipefail
venv="$1"
[ -x "$venv/bin/python" ] && exit 0
python3 -m venv --system-site-packages "$venv"
torch_pin="torch==$(python3 -c 'import torch; print(torch.__version__)')"
"$venv/bin/python" -m pip install -q "$torch_pin" \
  "transformers==5.24.1" "trl==1.14.2" "peft==0.22.0" "accelerate==1.11.0" "datasets==5.0.1" "ray==2.58.0" \
  "ruamel.yaml==0.19.1" "openai==1.109.1" "ddgs==9.14.4" "backoff==2.2.1" "mcp==1.30.0" "boto3==1.43.0" \
  "s3fs==2026.6.0" "multiprocess==0.70.19" "flash-linear-attention==0.6.0" "pytest"
