# Open PerfectBlend 数据生成记录

## 数据来源与用途

下载目录为 `/extra_panyu/hf/data/datasets/mlabonne/open-perfectblend`，生成产物位于 `scripts/generated_data/mlabonne/open-perfectblend/`。目标是取源数据的 prompt，用指定 Qwen 主干生成可训练回复。数据生成和接受长度评测分别维护；生成端记录有效样本、输出长度、停止原因和耗时，逐位置投机计数由评测端记录。[生成脚本](../data_generation/) · [生成产物](../generated_data/mlabonne/open-perfectblend/)

## 历次任务

| 历史设置 | 本地记录和处理 |
| --- | --- |
| Qwen3.8-27B BF16，双模式，长输出 | 先为同一 prompt 分别生成 thinking 和 non-thinking，讨论过 32K 与 128K 的上限和耗时。旧目录 `Qwen3.8-27B/` 保留 MTP 开关对照 |
| Qwen3.8-27B BF16，双模式，8K | 切换至 8,192 token，允许全部重跑，断点与 Git 提交号解耦。对应 `Qwen3.8-27B-max8192/`，重跑前的快照有 `before-rerun` 后缀；历史中随后要求停止生成 |
| Qwen3.5-9B，双模式，8K | 四集接受长度测试后生成，随后按要求停止。进度快照为 158,256 个输入、146,415 个有效配对 |
| Qwen3.8-27B-FP8，双模式，4K | 单独目录 `Qwen3.8-27B-FP8-max4096/`，有部分输出，随后按要求停止。长度上限、数据和完成量不同，仅凭两种模型的进度日志不足以比较 BF16 与 FP8 的推理速度 |
| Qwen3.8-27B BF16，仅 non-thinking，128K | 最终将输入分成 4 组，只生成第 1 组，其余按需处理。训练读取以各组 `verified.json` 为准 |

表中部分任务来自运行时 `progress.json` 快照；整组完成数量以校验文件为准。历史剩余天数随 prompt 长度分布、模式、模型和吞吐改变。128K 是每条输出上限，实际用时取决于生成 token 数。

## 采样与 MTP 对照

生成器使用 TP8、最多同时调度 192 条序列，原生 MTP3、probabilistic/block、关闭 adaptive verification。Qwen3.8-27B 的 thinking 使用 temperature 1、top_p 0.95、presence_penalty 0；non-thinking 使用 temperature 0.7、top_p 0.8、presence_penalty 1.5。两者 top_k 20、min_p 0、repetition_penalty 1。Qwen3.5-9B 的 thinking 使用 presence_penalty 1.5。生成预算按每种模式的一次生成计算，thinking 模式的推理内容和最终回答共享预算。[生成参数与有效性检查](../data_generation/generate_open_perfectblend.py)

BF16 长输出旧任务的 MTP 开关实验重放了三个 512 条分片，共 1,536 个 prompt。thinking 开/关分别为 **5,577 / 4,066 token/s**；non-thinking 为 **7,106 / 4,151 token/s**；两种模式合计 **5,715 / 4,044 token/s**。这些是该模型、硬件和样本的对照结果。[MTP 对照明细](../generated_data/mlabonne/open-perfectblend/Qwen3.8-27B/mtp-ab-RuLxL3Im/comparison.csv)

## 四份输入和训练取数

分组根目录为 `scripts/generated_data/mlabonne/open-perfectblend/Qwen3.8-27B-max131072-non_thinking/random4-seed42/`。种子 42，共 1,884,551 个互不重复的 prompt ID，每组覆盖全部 8 个数据来源。各组输入数依次为 471,138、471,138、471,138、471,137。分组中的 `inventory.json` 保存来源分布。

**第 1 份已完成校验。** 471,138 个输入中有 **471,134** 个可训练样本；3 条为空，1 条达到输出上限。合计输出 430,490,858 token，P95 为 2,508，P99 为 7,038，139 条超过 32K。第 2～4 份已准备输入，后续可选单组生成。[第 1 份校验结果](../generated_data/mlabonne/open-perfectblend/Qwen3.8-27B-max131072-non_thinking/random4-seed42/group-01/verified.json) · [第 2～4 份启动、续跑和读取示例](../data_generation/open_perfectblend_groups.md)

- **双模式任务**按同一 prompt ID 配对。`thinking/` 和 `non_thinking/` 分开保存原始输出；thinking 的推理和最终回复放在对应 assistant 消息的 `reasoning_content` 和 `content` 字段。只有两种模式均有效，才计入 `training_pairs/` 的有效配对。
- **单模式任务**从 `training_samples/part-*.jsonl` 读取有效索引，使用 `part`、从 0 开始的 `row` 和 `prompt_id` 回到同组 `non_thinking/` 找原始回复。训练目标为最后一条生成的 assistant 回复。
- **异常和截断样本**保留在原始 JSONL，带 `finish_reason` 和 `trainable`。有效样本要求正常停止且最终回复非空，thinking 还要求推理内容非空。读取训练数据时使用有效索引；整组校验覆盖 pilot 分片。
