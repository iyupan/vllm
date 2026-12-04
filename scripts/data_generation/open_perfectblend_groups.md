# Open PerfectBlend 第 2～4 份训练数据使用说明

本轮只运行第 1 份。后续需要哪一份，就单独启动那一份。四份输入都已准备好，直接使用已有目录即可。下文的启动命令生成训练数据；模型微调使用最后一节的样本读取方式。

| 分组 | 输入 prompt 数 | 本轮安排 |
| --- | ---: | --- |
| `group-01` | 471,138 | 本轮生成 |
| `group-02` | 471,138 | 留待后续 |
| `group-03` | 471,138 | 留待后续 |
| `group-04` | 471,137 | 留待后续 |

分组根目录为 `scripts/generated_data/mlabonne/open-perfectblend/Qwen3.8-27B-max131072-non_thinking/random4-seed42/`。分组使用固定种子 42，四组共 1,884,551 个互不重复的 prompt ID，每组均包含全部 8 个数据来源。每组的 `inventory.json` 记录输入条数、来源分布和 prompt ID 摘要。

## 按需生成其中一份

等本轮任务结束或 8 张 GPU 已释放后执行。下面以第 2 份为例。要生成第 3 或第 4 份，只需将组号改为 `3` 或 `4`，每次执行一组。若省略组号，脚本会选择旧的全量任务目录。

```bash
cd /extra_panyu/project/vllm
export OPEN_PERFECTBLEND_MODEL=Qwen3.8-27B
export OPEN_PERFECTBLEND_MODE=non_thinking
export OPEN_PERFECTBLEND_MAX_TOKENS=131072
export OPEN_PERFECTBLEND_GROUP=2

group_dir=$(PYTHONPATH=scripts/data_generation .venv/bin/python -c 'from prepare_open_perfectblend import ROOT; print(ROOT)')
test -s "$group_dir/inventory.json" && nohup setsid bash scripts/data_generation/run_open_perfectblend.sh \
    </dev/null >>"$group_dir/launcher.log" 2>&1 &
```

生成配置与第 1 份一致。使用本地 BF16 模型 `/extra_panyu/hf/model/Qwen/Qwen3.8-27B`，关闭 thinking，TP8，最多同时调度 192 条序列。原生 MTP 每步最多起草 3 个 token，采用 probabilistic / block。采样参数为 temperature 0.7、top_p 0.8、top_k 20、presence_penalty 1.5、min_p 0、repetition_penalty 1。每条回复最多 131,072 个输出 token，实际可用长度还受 262,144 token 上下文限制。

## 进度、续跑与完成标记

在上一步使用的 shell 中执行以下命令。启动阶段可查看 `run.log`；首个分片完成后会出现 `progress.json`。

```bash
tail -n 10 "$group_dir/run.log"
cat "$group_dir/progress.json"
```

如需与第 1 份一样边生成边校验并更新训练索引，可在相同环境中启动该组的校验器。

```bash
nohup setsid flock -n "$group_dir/live_verify.lock" \
    .venv/bin/python -u scripts/data_generation/verify_open_perfectblend.py --watch \
    </dev/null >>"$group_dir/verify_live.log" 2>&1 &
```

- `verified_progress.json` 记录实时校验器的进度。`checked.inputs` 为已检查的 prompt 数，`checked.trainable` 为有效训练样本数。
- 中断后以**同一组号和参数**重跑启动命令即可。生成器跳过 `_done/` 中已完成的分片，从第一个未完成的分片恢复。
- `generation_finished.json` 表示该组生成结束。启动脚本随后自动做整组校验；**`verified.json` 是整组可用于训练的完成标记**。`totals.inputs` 应等于该组清单的 prompt 数，`totals.trainable` 是该组可读取的训练样本数。

## 训练时读取有效回复

每组的 `non_thinking/part-*.jsonl` 保存原始回复，`training_samples/part-*.jsonl` 保存有效样本索引，包含 `part-pilot.jsonl`。每个索引条目通过 `part` 和从 0 开始的 `row` 定位同组原始文件中的一行，再用 `prompt_id` 核对。正常结束且回复非空的样本才进入索引。分片名会在各组重复，读取时应始终带上组目录。

下面的迭代器可直接用于训练数据加载。它逐分片读取有效样本，将原对话历史与本次生成的 assistant 回复拼成 `messages`。做仅针对本轮回复的监督训练时，使用最后一条 assistant 消息作为训练目标。

```python
import json
from pathlib import Path


def training_examples(group_dir):
    group = Path(group_dir)
    if not (group / "verified.json").is_file():
        raise ValueError(f"整组校验尚未完成：{group}")
    for index in sorted((group / "training_samples").glob("part-*.jsonl")):
        with index.open() as refs, (group / "non_thinking" / index.name).open() as data:
            rows = enumerate(data)
            for line in refs:
                ref = json.loads(line)
                assert ref["part"] == index.stem
                for offset, raw in rows:
                    if offset == ref["row"]:
                        break
                else:
                    raise ValueError(f"索引行超出分片或顺序异常：{ref}")
                record = json.loads(raw)
                assert record["prompt_id"] == ref["prompt_id"] and record["trainable"]
                yield {
                    "prompt_id": ref["prompt_id"],
                    "messages": record["prompt"] + record["completion"],
                }
```
