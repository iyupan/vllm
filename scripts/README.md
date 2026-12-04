# 脚本入口

从仓库根目录执行以下命令，Python 使用仓库的 `.venv/bin/python`。

| 目录 | 用途 |
| --- | --- |
| [data_generation/](data_generation/) | 准备 Open PerfectBlend 输入、生成双模式训练样本、断点续跑和配对校验 |
| [acceptance_bench/](acceptance_bench/) | 评测投机接受长度、分位置接受率、吞吐量和数据集得分，历史入口在 `archive/` |
| `generated_data/` | 训练样本、输入分片、运行日志和断点 |
| `output/` | 基准评测汇总表 |

生成端使用原生 MTP 加速，记录生成耗时、输出长度、停止原因和配对数。投机接受统计由评测端采集。

## 生成训练数据

已有四份随机分组的启动、续跑与训练取数步骤见[第 2～4 份训练数据使用说明](data_generation/open_perfectblend_groups.md)。

默认输出上限为 8,192 token，两种模式分别应用；thinking 和最终回复共用一次生成预算。8K 断点位于 `Qwen3.8-27B-max8192/`。处理旧的 128K 运行时，给相应命令设置 `OPEN_PERFECTBLEND_MAX_TOKENS=131072`。首次准备输入时，先执行 `.venv/bin/python scripts/data_generation/prepare_open_perfectblend.py`。

```bash
bash scripts/data_generation/run_open_perfectblend.sh
```

生成 Qwen3.5-9B 数据时，先执行 `export OPEN_PERFECTBLEND_MODEL=Qwen3.5-9B`，再按相同步骤准备输入、生成和校验。8K 输出位于 `scripts/generated_data/mlabonne/open-perfectblend/Qwen3.5-9B-max8192/`。

生成 Qwen3.8-27B-FP8 的 4K 数据时，设置 `OPEN_PERFECTBLEND_MODEL=Qwen3.8-27B-FP8` 和 `OPEN_PERFECTBLEND_MAX_TOKENS=4096` 两个环境变量后，使用同一组命令。

只生成 Qwen3.8-27B 的 128K 直接回复时，设置以下环境变量后使用同一组准备、生成和校验命令。每条回复最多 131,072 个 token。原始输出位于该任务的 `non_thinking/`，正常结束且非空的回复索引位于 `training_samples/`。

```bash
export OPEN_PERFECTBLEND_MODEL=Qwen3.8-27B
export OPEN_PERFECTBLEND_MODE=non_thinking
export OPEN_PERFECTBLEND_MAX_TOKENS=131072
```

要将已准备好的 prompt 随机均分为四份，在相同的模型、模式和长度设置下运行以下命令。种子固定为 42，同一 prompt ID 只属于一份。用 `OPEN_PERFECTBLEND_GROUP` 指定生成或校验的份数，运行器仅处理选中的一份。

```bash
unset OPEN_PERFECTBLEND_GROUP
.venv/bin/python scripts/data_generation/split_open_perfectblend.py
export OPEN_PERFECTBLEND_GROUP=1
bash scripts/data_generation/run_open_perfectblend.sh
```

以下命令单独校验一个已完成分片。

```bash
.venv/bin/python scripts/data_generation/verify_open_perfectblend.py --part part-00000
```

## 评测接受率和吞吐量

```bash
bash scripts/acceptance_bench/infer_mtp_benchmark.sh --help
bash scripts/acceptance_bench/infer_mtp_benchmark_speed.sh --help
bash scripts/acceptance_bench/compare_mtp_throughput.sh --help
```

Open PerfectBlend 的 MTP 开关对照使用 `open_perfectblend_mtp.py`。在生成运行目录下指定独立的对照子目录；`compare` 使用前三个已完成分片的 MTP 基线重跑关闭 MTP 的对照，`report` 读取已有对照结果并生成 CSV。

旧的外部 Python 驱动如果从 `scripts/` 导入 `test_mtp_normal_bench`、`score_aime25` 等模块，将导入路径改为 `scripts/acceptance_bench/`，或在运行时把该目录加入 `PYTHONPATH`。

详细选项见[通用评测指南](acceptance_bench/infer_mtp_benchmark.md)和 [SPEED 评测指南](acceptance_bench/infer_mtp_benchmark_speed.md)。
