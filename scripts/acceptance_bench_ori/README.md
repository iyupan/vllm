# `scripts/acceptance_bench_ori` — 原生单轮投机解码评测套件

本目录为全新的原生单轮（single-pass）投机解码评测实现，与保留的旧版两轮实现
`scripts/acceptance_bench/` 完全隔离，使用独立输出目录
`scripts/output/acceptance_bench_ori/` 与独立汇总表
`acceptance_bench_ori_汇总.xlsx`。

## 核心特点

1. **原生单轮生成 + 精确分阶段拆分**：
   - 使用 vLLM 原生 `per_request_spec_decode_metrics="detailed"`，每个样本仅调用一次
     `llm.generate()`（默认 `max_tokens=65536`，避免把思考与回答拆成两次生成带来的额外
     prefill 与截断偏差）。
   - 根据 `</think>` token 边界自动拆分并统计 **全程（overall）/ 思考（thinking）/ 回答（response）**
     三段接受长度、各位置接受率（Pos 1..K）与单样本指标。
   - 每个静态数据集批次自动与 Prometheus 引擎计数器做守恒校验（rounds / proposed / accepted / positions 100% 一致）。
2. **8 个评测集（支持套组别名）**：
   - `core4`：`aime25` (30)、`gpqa` (198)、`gsm8k` (1319)、`mtbench` (80)
   - `coding_tools`：
     - `lcbv6`：LiveCodeBench v6（1055 题，支持隔离 Python 子进程执行 `stdin` 与 `functional` 用例判分）
     - `swebench_replay`：SWE-agent 多轮真实代码/Bash 轨迹回放（默认确定性采样 200 条长上下文多轮前缀）
     - `tau_airline`：官方 τ-bench Airline（50 任务，批量多轮工具调用 + 官方 `calculate_reward`）
     - `tau_retail`：官方 τ-bench Retail（115 任务，批量多轮工具调用 + 官方 `calculate_reward`）
   - `all`：`core4` + `coding_tools`（共 8 个）
   - 另可选：`swebench_issue_only`（SWE-bench Verified 500 条 issue 描述）
3. **断点续跑与独立导出**：
   - 静态数据集按 batch 落盘 `0000.json, ...`，已完成的数据集自动跳过。
   - 自动导出 `results.csv` 与四工作表 Excel `acceptance_bench_ori_汇总.xlsx`
     （`总览对比`、`分阶段与分步接受率`、`数据集得分与吞吐`、`运行配置`）。

## 目录结构

- `runner.py`：统一 CLI 入口（支持 `dflash` / `dspark` / `mtp` / `none`）
- `metrics.py`：`PhaseStats`、`split_request_spec_metrics`、引擎指标守恒校验
- `datasets.py`：8+1 数据集加载与套组解析
- `graders.py`：AIME25 / GPQA / GSM8K / LiveCodeBench v6 判分与 MT-Bench LLM Judge
- `tau_runner.py`：官方 τ-bench 批量多轮交互与仅统计 Agent 轮次的投机指标聚合
- `export.py`：`results.csv` 与 `acceptance_bench_ori_汇总.xlsx` 汇总导出器
- `test_ori.py`：单元测试

## 使用示例

### 1. 运行完整 8 数据集（Thinking 模式 + DFlash/DMTP）

```bash
.venv/bin/python -m scripts.acceptance_bench_ori.runner \
  --run-name qwen38_27b_dmtp_1norm_s28000 \
  --target-model /extra_panyu/hf/model/Qwen/Qwen3.8-27B \
  --target-label Qwen3.8-27B \
  --draft-model /extra_panyu/exp/DeepSpec/dmtp_qwen3_8_27b_1norm_hidden_sandwich_4k_run1/step_28000 \
  --draft-label "DMTP 1norm hidden sandwich" \
  --draft-step 28000 \
  --spec-method dflash \
  --num-spec-tokens 7 \
  --datasets all
```

### 2. 仅运行代码与多轮工具调用套组（`coding_tools`）

```bash
.venv/bin/python -m scripts.acceptance_bench_ori.runner \
  --run-name qwen38_27b_coding_tools \
  --target-model /extra_panyu/hf/model/Qwen/Qwen3.8-27B \
  --draft-model /extra_panyu/exp/DeepSpec/dmtp_qwen3_8_27b_1norm_hidden_sandwich_4k_run1/step_28000 \
  --spec-method dflash \
  --datasets coding_tools
```

### 3. 快速冒烟验证

```bash
.venv/bin/python -m scripts.acceptance_bench_ori.runner \
  --run-name smoke_test \
  --target-model /extra_panyu/hf/model/Qwen/Qwen3.8-27B \
  --draft-model /extra_panyu/exp/DeepSpec/dmtp_qwen3_8_27b_1norm_hidden_sandwich_4k_run1/step_28000 \
  --spec-method dflash \
  --datasets aime25 lcbv6 swebench_replay tau_airline \
  --max-samples 2 \
  --max-model-len 16384 \
  --max-tokens 4096 \
  --tau-max-turns 6 \
  --skip-mtbench-judge
```

### 4. 单独重新导出 CSV 与 Excel 汇总表

```bash
.venv/bin/python -m scripts.acceptance_bench_ori.export
```
