# vLLM 开发与实验交接记录

截至 2026-12-07，涵盖本次对话从迁移 v0.34.0 分支、评测公开模型、生成训练数据，到适配 DeepSpec 草稿及测试 DFlash2 7600 步的工作。数值按本地工作簿、批次输出或校验清单归档。

| 后续要做的事 | 从哪里开始 |
| --- | --- |
| 找模型、比较采样参数、复核接受长度或得分 | [投机评测与 DeepSpec 检查点](benchmarks.md) |
| 给新模型或新 step 选择测试参数并入表 | [CSV 对应的测试参数与入表步骤](benchmarks.md#csv-对应的测试参数与入表步骤) |
| 识别 DMTP7 的 selector、布局并启动七步推理 | [DMTP7 checkpoint 识别、启动命令与验证记录](dmtp7_inference.md) |
| 用脚本筛选历次四数据集结果 | [接受长度、得分、吞吐量 CSV](acceptance_results.csv)，每行是一份工作簿中的一个模型配置 |
| 读取有效训练样本、恢复某个分组、查看 MTP 开关对照 | [Open PerfectBlend 数据生成记录](generation.md) |
| 找分支、代码变更或环境 | 见下方开发时间线及[脚本入口](../README.md) |

## 开发时间线

1. **分支迁移。** 早期用 `568afb3a13806beb53bb2e6bd518269357b237c0` 作差异比较。后续以标签 `v0.34.0`（`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`）建立 `releases/v0.34.0-py`。移植范围是已有评测脚本及新分支能支持的特性。对话中曾排查和清理 `csrc` 改动，脚本移植提交 `b0b46a3a44` 的文件清单中没有 `csrc`。
2. **脚本整理。** 原 `test_mtp_acceptance_rate_pz.py`、`test_mtp_acceptance_rate_speed.py` 分别改名为 `test_mtp_normal_bench.py`、`test_mtp_speed_bench.py`。提交 `312f142fb5` 增加模型专用 AIME25 入口；`6f7c64f1b2` 将接受长度评测和可续跑的数据生成拆为两个独立目录。格式、拼写按钩子处理，已有 `nothink` 命名按对话约定保留。
3. **基准扩展。** 从 AIME25 的四种草稿与验证组合扩展到四数据集、两轮采样设置，另做关闭 thinking 的对照。Qwen3.5-9B 补入两轮结果；GLM 的 low 单独标记。工作簿、算分方式及例外见评测记录。
4. **生成训练数据。** 比较过 128K、8K、4K、BF16、FP8、双模式和仅直接回复。提交 `5e7f4c4573` 解除生成断点与 Git 版本绑定，`a027701a1c` 支持模型切换和固定随机分组。最终完成 BF16 128K non-thinking 第 1 份，另三份按需启动。
5. **Qwen4。** 在同一仓库建立独立分支 `qwen4-moe`，引入 Qwen4 MoE PR #71659 并移植脚本和生成相关提交；本地分支头为 `f731ce2462`。本轮有产物的是 Qwen4-35B-A3B 原生 MTP3、TP8、`reasoning_effort=off` 四集评测，见 non-thinking 工作簿。
6. **DeepSpec。** 冻结 Qwen3.8-27B 主干，逐步验证 DSpark、DMTP7、MTP7、DFlash2 草稿。提交 `63aad38026` 涵盖 DMTP7 和 MTP7 适配。DFlash2 配置和权重映射位于当前工作区修改中，复现时需要一起保留。最近一次结果为 DFlash2 1:1 的 7600 步。

## 仓库与环境快照

| 项目 | 归档时状态 |
| --- | --- |
| 仓库 | `/extra_panyu/project/vllm` |
| origin / upstream | `git@github.com:iyupan/vllm.git` / `git@github.com:vllm-project/vllm.git` |
| 当前分支 | `releases/v0.34.0-py` 位于 `63aad38026`，本地记录的 origin 分支位于 `a027701a1c` |
| Python 环境 | 仓库 `.venv/bin/python`，安装元数据显示 vLLM 0.34.0 以 editable 方式指向当前仓库。对话使用的安装命令为 `uv pip install -e . --torch-backend=auto` |
| 提交与产物 | 对话曾按明确指令提交、推送，使用 GitHub SSH。日常整理按当次授权决定暂存、提交和推送。`scripts/output/` 和生成的大文件保存在本机 |
| 当前 DFlash2 工作区改动 | `vllm/config/speculative.py`、`vllm/model_executor/models/qwen3_dflash2.py`、`tests/test_config.py`、`docs/features/speculative_decoding/README.md` |

远端分支状态取自本地 Git 引用。最新发布版、远端同步状态和正在运行的进程都应在需要时重新查询。对话中的安装清理、SSH 配置和用时估算属于当时的操作上下文；当前环境及已完成数量分别以安装元数据和产物校验标记为准。

## 另一次训练脚本排查

对话还查看了 `/public/sunyusen/main/Megatron-LM-cla-loop/train_scripts/train_DeepSeek_4k_nonloop_L44_128E_enc_first_continue100B_bf16.sh`。脚本以 `SAVE_DIR` 接受保存根目录，并将实验名拼入运行目录。启动时优先从自己的 checkpoint 恢复，否则从指定的 Enc-first L44 第 36000 步续训；它显式拒绝外部 `LOAD_CHECKPOINT_PATH`。按现有入口无法仅靠清空加载路径实现从零训练。这一项是脚本检查，本次 DeepSpec 指标来自另一套训练目录。
