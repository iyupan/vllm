# 投机评测与 DeepSpec 检查点

## 早期 AIME25 四场景

`draft_sample_method` 选择 `greedy` 或 `probabilistic`；`rejection_sample_method` 选择 `standard` 或 `block`，两者组合为四场景。目标模型的 temperature 是独立参数。DSpark 的草稿长度是每轮提出的 token 数，实际投机轮数由生成过程决定。项目还提供其他验证模式；历史四场景只比较这两种验证方法。

早期 DeepSeek-V4.1-Flash-1017、GLM-5.3-Flash 和 Qwen3-14B 的 AIME25 输出在 `/extra_panyu/output_text_pz/<模型名>/aime25/`。各场景的 `comparison.csv` 记录分数、投机轮数、提出数、接受数、接受长度和分位置结果。模型专用入口分别是 `infer_deepseek_v41_aime25.sh`、`infer_glm53_flash_aime25.sh`、`infer_qwen3_14b_dspark_aime25.sh`。通用入口和普通、SPEED 两种协议的参数见[脚本目录](../acceptance_bench/)。

**Qwen3-14B 的 5.30 和 3.88 来自两种测法。** 早期 30 题关闭 thinking、温度 1、top_p 0.95、top_k 20，四场景按 greedy/standard、greedy/block、probabilistic/standard、probabilistic/block 排列，接受长度为 4.331、4.517、5.143、5.302。最后一组得 8/30。相同采样设置的四集 thinking 版在 AIME25 为 3.882；后来的四集 non-thinking 版改为 top_p 0.8、top_k 100，AIME25 为 4.902。原始四场景见 [comparison.csv](/extra_panyu/output_text_pz/Qwen3-14B/aime25/dspark7/nothink-temp1-Qe1oEMAn/comparison.csv)。

## 四数据集比较

| 记录 | 覆盖范围 |
| --- | --- |
| [第一轮 thinking](../output/spec_decode_四数据集对比.xlsx) | 温度 1，top_p 0.95，top_k 20；9 种配置 |
| [第二轮 thinking 与两轮对比](../output/spec_decode_top_p0.8_top_k100_两轮对比.xlsx) | 温度 1，top_p 0.8，top_k 100；34 种配置。后补的检查点只记录实际运行轮次 |
| [non-thinking / GLM low](../output/spec_decode_nonthink_temp1_top_p0.8_top_k100_四数据集对比.xlsx) | 温度 1，top_p 0.8，top_k 100；14 种配置，含 Qwen4 |
| [可筛选的 CSV 快照](acceptance_results.csv) | 57 行，按工作簿、模式、采样参数、主干、草稿、步数筛选。三列客观题分数为答对题数，MT-Bench 为均分 |

每种配置覆盖 AIME25 30 题、GPQA Diamond 198 题、GSM8K 1,319 题、MT-Bench 80 题。MT-Bench 将每题的两轮题干合并，使用 DeepSeek-V4.1-Flash-1017 和 `single-v1` 模板按 1–10 分评判，DeepSeek 组为自评。thinking 分思考和回答两段，每段上限 32,768 token；non-thinking 每题一次生成，上限 32,768。GLM 的 `reasoning_effort=low` 仍可能输出思考，其计数包含思考，打分读取最终回复。

各轮四集评测使用 probabilistic/block、seed 42、min_p 0、presence_penalty 1.5、repetition_penalty 1。硬件为 NVIDIA L20X，通常 TP8；Qwen3.8-27B 配 Red Hat DSpark 的草稿有 20 个注意力头，TP8 加载失败，获确认后单独用 TP4 补测。比较吞吐量时须同时看硬件列。最初两轮题集和输出在 `/extra_panyu/output_text_pz/spec-suite-9cmJYUm1/` 和 `/extra_panyu/output_text_pz/spec-suite-p08-k100-hnEIs92e/`。

- 平均接受长度 = 1 + 接受的草稿 token 数 / 投机轮数，四集加权时先加总计数。
- 第 i 位接受率 = 第 i 位接受数 / 全部投机轮数。Excel 的「分步接受数」「分步接受率」「阶段统计」保存了对应的分子和分母。
- 吞吐量 = 总输出 token 数 / 总生成秒数。模型加载、预热和 MT-Bench 裁判耗时单列在生成统计之外。

## CSV 对应的测试参数与入表步骤

给新模型或新训练 step 补四集结果时，先选择下面一行。三份 Excel 共用 [acceptance_results.csv](acceptance_results.csv) 作为可检索汇总，每行的 `workbook` 给出来源，`mode`、采样列、草稿步数和 TP 列给出测试参数。

| 想比较的历史结果 | mode | temperature / top_p / top_k | 单题生成上限 | 结果写入 |
| --- | --- | --- | --- | --- |
| 第一轮 thinking 基线 | `thinking` | 1 / 0.95 / 20 | 思考、回答各 32,768 | [第一轮 thinking 表](../output/spec_decode_四数据集对比.xlsx)及汇总 CSV |
| 第二轮 thinking、近期 DeepSpec 检查点 | `thinking` | 1 / 0.8 / 100 | 思考、回答各 32,768 | [第二轮 thinking 表](../output/spec_decode_top_p0.8_top_k100_两轮对比.xlsx)及汇总 CSV |
| 同采样的直接回复对照 | `non_thinking` | 1 / 0.8 / 100 | 一次生成 32,768 | [non-thinking 表](../output/spec_decode_nonthink_temp1_top_p0.8_top_k100_四数据集对比.xlsx)及汇总 CSV |
| GLM-5.3-Flash 的 low 对照 | `low` | 1 / 0.8 / 100 | 思考、回答共用一次 32,768 | 同一份 non-thinking 表；CSV 保留 `low` |

这四行共用 `draft_sample_method=probabilistic`、`rejection_sample_method=block`、`enable_adaptive_verification=false`、`min_p=0`、`presence_penalty=1.5`、`repetition_penalty=1`、`seed=42`。草稿类型、步数和 TP 跟随要对照的模型行；Qwen3.8-27B 配 Red Hat DSpark 的历史硬件是 TP4。GLM low 使用 `reasoning_effort=low`，Qwen4 直接回复使用 `reasoning_effort=off`。

**例：补测下一个 Qwen3.8-27B + DeepSpec DFlash2 1:1 step。** 要和 7600 步比较，选第二行，复用 [7600 步场景配置](../output/think-temp1-p08-k100-dflash2-sTV-s7600/dflash2-sum1_sTV_run1-s7600/config.json) 和同一份题集，使用 `method=dflash`、7 个草稿 token、TP8、上下文 73,728、最多并发 192。将草稿路径改为新的固定 `step_<N>`，新建输出目录，记录权重摘要和对齐结果。实际补测了哪一轮，就填写那一轮的结果；两轮均有同配置实测值时才计算两轮差值。

### 完成后的入表顺序

1. 核对运行目录的 `config.json`、模型和草稿身份，确认 AIME25 / GPQA Diamond / GSM8K / MT-Bench 分别有 30 / 198 / 1,319 / 80 份作答。客观题记录正确数；MT-Bench 沿用 DeepSeek-V4.1-Flash-1017 的 `single-v1` 裁判，记录有效评分数和均分。
2. 用原始批次更新所选 Excel 的接受长度、阶段计数、分步接受数和接受率、得分及吞吐量。核对各位置接受数之和等于接受总数，四集长度为 `1 + 总接受数 / 总投机轮数`，四集吞吐量为 `总输出 token / 总生成秒数`。
3. 从已核验的 Excel 同步一行到汇总 CSV。按 `workbook + mode + target + draft + draft_steps + target_tp + 采样参数` 查重，`draft` 包含训练配置和 step；同一训练配置按 step 相邻排列。回读该行，比对四个数据集、加权长度、三项正确数、MT-Bench 均分及吞吐量。

### 其他同名 CSV 的用法

| 文件或来源 | 测法与写入粒度 |
| --- | --- |
| 早期 AIME25 的 `comparison.csv` | 每个模型、思考模式及采样设置使用独立运行目录，30 题，每个起草/验证组合一行。Qwen3-14B 的 `nothink-temp1` 为 T=1、p=0.95、k=20、seed=42、DSpark7；GLM 的 `four-scenes` 同样采样，使用 MTP7、TP8、`reasoning_effort=max`。DeepSeek 两个目录使用内置 DSpark5。早期 CSV 缺失的采样值需从该次运行记录核实，不能用后来脚本的默认值补写。单集结果保留在对应运行目录 |
| 两轮四集套件的中间 CSV | 同一运行目录内共用该轮的参数。按模型看 `model_comparison.csv`，按模型和数据集看 `summary.csv`，按阶段和位置看 `phase_metrics.csv`，按题看 `scores_by_question.csv`，按完成题数看 `progress.csv`。第一轮目录为 `spec-suite-9cmJYUm1`，第二轮为 `spec-suite-p08-k100-hnEIs92e`，均在 `/extra_panyu/output_text_pz/` 下 |
| Open PerfectBlend 的 [MTP 开关 comparison.csv](../generated_data/mlabonne/open-perfectblend/Qwen3.8-27B/mtp-ab-RuLxL3Im/comparison.csv) | 相同三个 512 条分片、BF16、TP8、128K 输出预算，比较原生 MTP3 probabilistic/block 与关闭 MTP。thinking 用 T=1、p=0.95、presence_penalty=0；non-thinking 用 T=0.7、p=0.8、presence_penalty=1.5。两者 k=20，生成 seed 按 prompt ID 派生。按分片和模式记录 token/s、有效完成数/小时，再计算合计；结果保存在生成实验的 A/B 对照目录 |

## 模型、方法与路径

公开权重根目录为 `/extra_panyu/hf/model/`，后接组织名和模型名。独立草稿需要配合对应主干加载。

| 主干 | 已测草稿 |
| --- | --- |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 内置 DSpark，四集 5 步 |
| `Qwen/Qwen3-14B` | `deepseek-ai/dspark_qwen3_14b_block7`，7 步 |
| `zai-org/GLM-5.3-Flash` | 原生 MTP 7 步、`incoai/GLM-5.3-Flash-DFlash2` 7 步、`RedHatAI/GLM-5.3-Flash-speculator.dspark` 8 步 |
| `Qwen/Qwen3.8-27B` | 原生 MTP 3/7 步、`incoai/Qwen3.8-27B-DFlash2` 7 步、`RedHatAI/Qwen3.8-27B-speculator.dspark` 8 步、下表各 DeepSpec 草稿 |
| `Qwen/Qwen3.5-9B`、`Qwen/Qwen4-35B-A3B` | 原生 MTP 3 步；Qwen4 的 non-thinking 四集加权为 2.4782 |

Qwen3.8-27B 的原生 MTP 层使用 full attention，主模型常规返回的 hidden 经过最终 RMSNorm，随后才计算 LM head；MTP 在拼接前还会对 hidden 和 token embedding 分别归一化。独立草稿可另外取中间层 hidden。Inco DFlash2 和 Red Hat DSpark 的 Qwen3.8 草稿配置均列出 sliding attention；本地 DeepSpec DSpark、DMTP7 和 DFlash2 的配置则列出 full attention。具体模型应核对各自的 `config.json`。[主模型前向](../../vllm/model_executor/models/qwen3_next.py) · [原生 MTP 实现](../../vllm/model_executor/models/qwen3_5_mtp.py)

## DeepSpec 训练与推理适配

训练项目为 `/extra_panyu/project/DeepSpec`，冻结主干 `Qwen/Qwen3.8-27B`，仅训练草稿。参考训练配置依次为 `config/dspark/dspark_qwen3_8_27b_4k.py`、`config/dmtp7/dmtp7_qwen3_8_27b_4k.py`、`config/mtp7/mtp7_qwen3_8_27b_4k.py` 和 `config/dflash2/dflash2_qwen3_8_27b_4k.py`。同一配置的实际训练参数以对应检查点内的 `train_config.py` 和 `config.json` 为准。

| 草稿 | 四集 thinking 已测训练步数 | vLLM 方法 |
| --- | --- | --- |
| DSpark，record_run2 | 7600、10400、12800、14000 | `dspark` |
| DMTP7，record_sandwich_1norm_run1 | 9400、12200、14000、14200 | `dspark`，使用 DMTP7 适配 |
| MTP7，record_lr2e-4_run1 | 800、1400、3600、5800 | `mtp`，指定外部草稿目录 |
| DFlash2，run3 / sum1_run1 | 各 1600 | `dflash` |
| DFlash2，sum1_sTV 1:9 / 9:1 | 各 1600、2800、4800 | `dflash` |
| DFlash2，sum1_sTV 1:1 / dpace | 1:1 为 1600、4800、7600；dpace 为 2800 | `dflash` |

检查点根目录为 `/extra_panyu/exp/DeepSpec/`，草稿目录使用 `<训练名称>/step_<步数>`。以固定步数及权重摘要识别实验；`step_latest` 会随训练变化，历史已测步数也可能被轮转。近期盘点中还找到 run3 的 2800 步、sum1_run1 的 4800 步；这两项未纳入当时指定的 sTV 补测。已测配置与得分见 CSV。

新 DMTP7 草稿的布局、selector、已验证的固定步数和单条推理命令见 [DMTP7 checkpoint 识别与推理](dmtp7_inference.md)。

本地 DSpark、DMTP7 和 DFlash2 使用 mask ID `248063`；公开 Qwen3.8 Red Hat DSpark 为 `248077`，Inco DFlash2 为 `248070`。DeepSpec DFlash2 的 `block_size=8` 由一个锚点和七个草稿位置组成。vLLM 将训练配置顶层字段映射到 `dflash_config`，并将卷积和 selector 权重名称映射至运行时实现。DeepSpec 训练状态分片用于续训，推理加载主干、草稿配置及 `model.safetensors`。[DFlash2 模型实现](../../vllm/model_executor/models/qwen3_dflash2.py) · [最初七步测试驱动](../output/think-temp1-p08-k100-deepspec7/deepspec7_suite.py)

### sTV 检查点结果

下表是四数据集按投机轮数加权的接受长度。空位表示工作簿没有该组合的结果。

| 配置 | 1600 | 2800 | 4800 | 7600 |
| --- | ---: | ---: | ---: | ---: |
| 1:9 | 2.66702 | 2.86381 | 2.99954 | — |
| 1:1 | 2.78228 | — | 3.06831 | 3.14393 |
| 9:1 | 2.78235 | 2.93004 | 3.04195 | — |
| dpace | — | 2.94196 | — | — |

7600 步的 AIME25、GPQA、GSM8K、MT-Bench 接受长度分别为 3.49160、2.85478、4.47492、3.16032。分数依次为 27/30、180/198、1260/1319 和 8.4625/10。思考阶段为 3.04864，回答阶段为 4.69237。合计 1,154,197 轮、接受 2,474,516 个草稿 token，吞吐量 4,287.53 token/s。4800 步到 7600 步四集接受长度均升高，客观题得分有升有降。

**对齐复核。** 用 TP8 运行时捕获的同一输入和前驱 token 对照训练前向，比较 hidden、logits、Top-16 候选和最终提议分布。1600 步 9:1 在三条提示中的两条超过原最大总变差阈值 0.09（0.136、0.177）；1:9 的 2800 和 4800 步各有一条略超阈值（0.0927、0.0911）。7600 步三条中两条通过，算术提示的第 4 位重合 15/16，最大总变差 0.29373；固定运行时输入和候选后为 0.02203。Excel 保留实际 TP8 结果及这些差异。

继续同口径补测时可从[7600 步运行目录](../output/think-temp1-p08-k100-dflash2-sTV-s7600/)读取 `checkpoints.json` 中的源权重和 SHA-256、场景内 `config.json` 中的实际参数，以及各 `check-*.json` 中的对齐结果。`run.py`、`judge.py` 和 `export_thinking.py` 对应正式生成、评分和导表。新步数使用新场景和独立输出目录；历史导表脚本中的步数、汇总行数和相邻行排序与当次工作簿绑定。
