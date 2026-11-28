#!/usr/bin/env bash
# Run AIME 2025 with the GLM-5.3-Flash checkpoint's native MTP head.
# Example: bash scripts/acceptance_bench/infer_glm53_flash_aime25.sh --num-prompts 1
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv="$script_dir/../../.venv"
model_dir=/extra_panyu/hf/model/zai-org/GLM-5.3-Flash
output_dir=/extra_panyu/output_text_pz/GLM-5.3-Flash/aime25/mtp7
if [[ -z ${CUDA_HOME:-} && -x "$venv/cuda/bin/nvcc" ]]; then
    export CUDA_HOME="$venv/cuda"
fi
if [[ -n ${CUDA_HOME:-} ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "${VLLM_BENCHMARK_PYTHON:-$venv/bin/python}" "$script_dir/test_mtp_throughput.py" \
    --model-dir "$model_dir" --language-model-only --enable-thinking \
    --dataset MathArena/aime_2025 --split train --text-column problem \
    --num-spec-tokens 7 --tp 8 --max-num-seqs 30 \
    --max-model-len 40960 --max-tokens 32768 \
    --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 0.0 --seed 42 \
    --draft-sample-method greedy --rejection-sample-method standard \
    --save-output "$output_dir/output-$(date -u +%Y%m%dT%H%M%S%NZ).json" "$@"
