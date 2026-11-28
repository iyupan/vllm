#!/usr/bin/env bash
set -euo pipefail
script=$(realpath -- "${BASH_SOURCE[0]}")
cd -- "$(dirname -- "$script")/../.."
r=$(PYTHONPATH=scripts/data_generation .venv/bin/python -c 'from prepare_open_perfectblend import ROOT; print(ROOT)')
mkdir -p "$r"
exec 9>"$r/supervisor.lock"
flock -n 9 || exit 0
export CUDA_HOME=$PWD/.venv/cuda
export PATH="$PWD/.venv/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/.venv/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
echo "$$" > "$r/supervisor.pid"
for attempt in 1 2 3; do
    if [[ -s "$r/generation_finished.json" ]]; then break; fi
    if .venv/bin/python -u scripts/data_generation/generate_open_perfectblend.py >> "$r/run.log" 2>&1; then break; fi
    echo "worker exited at $(date -u), attempt $attempt" >> "$r/supervisor.log"
    sleep 35
done
test -s "$r/generation_finished.json"
.venv/bin/python scripts/data_generation/verify_open_perfectblend.py >> "$r/supervisor.log" 2>&1
