#!/bin/bash
# Test MTP acceptance rate on AIME 2025 dataset

# temp=0.0 (greedy)
#"${VLLM_BENCHMARK_PYTHON:-.venv/bin/python}" scripts/acceptance_bench/test_mtp_normal_bench.py \
#        --model-dir /public/panyu/hf/ckpt/Qwen/Qwen3.5-35B-A3B \
#        --dataset MathArena/aime_2025 --split train \
#        --text-column problem \
#        --mode chat \
#        --enable-thinking \
#        --reasoning-parser qwen3 \
#        --max-tokens 32768 \
#        --max-model-len 262144 \
#        --tp 8 \
#        --num-spec-tokens 3 \
#        --max-num-seqs 256 \
#        --temp 0.0 \
#        --save-output /extra_panyu/output_text_pz/Qwen/Qwen3.5-35B-A3B/aime25/output-think-32768.json

# temp=1.0 (thinking mode sampling)
#"${VLLM_BENCHMARK_PYTHON:-.venv/bin/python}" scripts/acceptance_bench/test_mtp_normal_bench.py \
#        --model-dir /public/panyu/hf/ckpt/Qwen/Qwen3.5-35B-A3B \
#        --dataset MathArena/aime_2025 --split train \
#        --text-column problem \
#        --mode chat \
#        --enable-thinking \
#        --reasoning-parser qwen3 \
#        --max-tokens 32768 \
#        --max-model-len 262144 \
#        --tp 8 \
#        --num-spec-tokens 3 \
#        --max-num-seqs 256 \
#        --temp 1.0 \
#        --top-p 0.95 \
#        --top-k 20 \
#        --min-p 0.0 \
#        --presence-penalty 1.5 \
#        --repetition-penalty 1.0 \
#        --save-output /extra_panyu/output_text_pz/Qwen/Qwen3.5-35B-A3B/aime25/output-think-32768-spec3-temp1.json

# temp=0.6 (moderate sampling)
"${VLLM_BENCHMARK_PYTHON:-.venv/bin/python}" scripts/acceptance_bench/test_mtp_normal_bench.py \
        --model-dir /public/panyu/hf/ckpt/Qwen/Qwen3.5-35B-A3B \
        --dataset MathArena/aime_2025 --split train \
        --text-column problem \
        --mode chat \
        --enable-thinking \
        --reasoning-parser qwen3 \
        --max-tokens 32768 \
        --max-model-len 262144 \
        --tp 8 \
        --num-spec-tokens 3 \
        --max-num-seqs 256 \
        --temp 0.6 \
        --top-p 0.95 \
        --top-k 20 \
        --min-p 0.0 \
        --presence-penalty 0.0 \
        --repetition-penalty 1.0 \
        --save-output /extra_panyu/output_text_pz/Qwen/Qwen3.5-35B-A3B/aime25/output-think-32768-spec3-temp0.6.json