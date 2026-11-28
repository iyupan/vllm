#!/usr/bin/env bash
# Run from any directory; pass --help for model and sampling options.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv="$script_dir/../../.venv"
if [[ -z ${CUDA_HOME:-} && -x "$venv/cuda/bin/nvcc" ]]; then
    export CUDA_HOME="$venv/cuda"
fi
if [[ -n ${CUDA_HOME:-} ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    # NVRTC loads its builtins by soname in Humming's compiler subprocess.
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "${VLLM_BENCHMARK_PYTHON:-$venv/bin/python}" \
    "$script_dir/infer_deepseek_v41_aime25.py" "$@"
