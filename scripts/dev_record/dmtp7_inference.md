# DeepSpec DMTP7 的 checkpoint 识别与推理

## 识别 checkpoint

主干使用 `/extra_panyu/hf/model/Qwen/Qwen3.8-27B`。草稿使用 `/extra_panyu/exp/DeepSpec` 下的固定 `step_<N>` 目录。以下命令读取草稿的 `config.json`，确认架构和推理权重，打印 vLLM 实际采用的布局。更换 checkpoint 时只需修改 `DRAFT`。

```bash
cd /extra_panyu/project/vllm
export DRAFT=/extra_panyu/exp/DeepSpec/dmtp7_qwen3_8_27b_4k_hidden_selector_run1/step_800
test -s "$DRAFT/model.safetensors" && jq -e '
  select(.architectures | index("Qwen3DMTP7Model")) |
  {architectures, layout: (.layout // (if .predecessor_slots then "predecessor" else "original" end)),
   use_selector: (.use_selector // false), selector_top_k, selector_rank, block_size, mask_token_id}
' "$DRAFT/config.json"
```

`architectures` 包含 `Qwen3DMTP7Model` 时选 `method="dspark"`。显式 `layout` 优先。旧配置缺少该字段时，`predecessor_slots=true` 对应 `predecessor`，其余情况对应 `original`。缺少 `use_selector` 时按 `false` 加载。推理读取 `model.safetensors`，同目录的 `training_state.rank*.pt` 用于恢复训练。

| 2026-12-08 已验证的草稿目录（相对 `/extra_panyu/exp/DeepSpec/`） | 生效布局 | selector | 草稿前向 |
| --- | --- | --- | --- |
| `dmtp7_qwen3_8_27b_4k_selector_run1/step_1200` | `original` | 开 | 各上下文位置都融合后继 token 的 embedding |
| `dmtp7_qwen3_8_27b_4k_hidden_selector_run1/step_800` | `hidden` | 开 | 上下文缓存投影后的 hidden，仅在首个草稿位置融合后继 token |
| `dmtp7_qwen3_8_27b_4k_predecessor_selector_run1/step_800` | `predecessor` | 开 | 草稿从最后一个上下文位置开始，本轮屏蔽该位置的上下文 KV，提议完成后恢复 |
| `dmtp7_qwen3_8_27b_4k_record_sandwich_1norm_run1/step_14200` | `original` | 关 | 使用旧版 DMTP7 草稿采样路径 |

这四份草稿的 `block_size=7`、`mask_token_id=248063`。启用 selector 的三份均为 `selector_top_k=16`、`selector_rank=256`。每个位置先按全词表 logits 取 Top-16，再根据前一个已选 token 给候选重打分；block 验证使用这份条件分布。生成参数中的 `top_k=100` 控制主模型采样，可以与 selector 的 16 同时使用。[训练前向](/extra_panyu/project/DeepSpec/deepspec/modeling/dmtp/qwen3/modeling.py) · [vLLM 配置识别](../../vllm/v1/worker/gpu/spec_decode/dspark/config.py) · [vLLM 草稿推理](../../vllm/v1/worker/gpu/spec_decode/dspark/speculator.py)

## 启动一次离线推理

在上一步已设置 `DRAFT` 的终端运行。示例使用两张 L20X、BF16、七步草稿、`probabilistic / block`，关闭自适应验证。请求按 non-thinking 模板生成，最多输出 64 个 token。按本机空闲卡号调整 `CUDA_VISIBLE_DEVICES`。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export CUDA_HOME="$PWD/.venv/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv/bin/python -c '
import json
import os
from pathlib import Path
from vllm import LLM, SamplingParams

draft = Path(os.environ["DRAFT"])
cfg = json.loads((draft / "config.json").read_text())
llm = LLM(
    model="/extra_panyu/hf/model/Qwen/Qwen3.8-27B",
    tensor_parallel_size=2, dtype="bfloat16", language_model_only=True,
    max_model_len=1024, max_num_seqs=4, gpu_memory_utilization=0.78,
    enforce_eager=True, disable_log_stats=False, seed=42,
    speculative_config=dict(
        method="dspark", model=str(draft), num_speculative_tokens=cfg["block_size"],
        draft_sample_method="probabilistic", rejection_sample_method="block",
        enable_adaptive_verification=False,
    ),
)
ids = llm.get_tokenizer().apply_chat_template(
    [{"role": "user", "content": "12 加 5 等于多少？只回答数字。"}],
    tokenize=True, return_dict=False, add_generation_prompt=True,
    enable_thinking=False, thinking=False,
)
params = SamplingParams(temperature=1, top_p=0.8, top_k=100, max_tokens=64, seed=42)
result = llm.generate([{"prompt_token_ids": list(ids)}], params)
print("回答", result[0].outputs[0].text)
for metric in llm.get_metrics():
    if metric.name.startswith("vllm:spec_decode_num_"):
        print(metric.name, getattr(metric, "value", getattr(metric, "values", None)))
'
```

按上例直接加载 hidden selector 的 step 800，实测回答为 `17`，1 轮提出 7 个草稿 token，接受 3 个，逐位置接受数为 `[1, 1, 1, 0, 0, 0, 0]`。

输出中 `spec_decode_num_drafts` 是投机轮数，`spec_decode_num_draft_tokens` 是提出数，`spec_decode_num_accepted_tokens` 是接受数，`spec_decode_num_accepted_tokens_per_pos` 依次给出第 1 至第 7 个草稿位置的接受数。单题输出用于确认推理链路；正式比较接受长度时按[四数据集测试参数与入表步骤](benchmarks.md#csv-对应的测试参数与入表步骤)运行。

## 与训练端对齐的记录

在 Qwen3.8-27B、BF16、TP2 下，各取连续 4 轮、每轮 7 个草稿位置，与 DeepSpec 训练前向逐位置比较。全词表提议分布的最大总变差距离分别为 `original` 0.0240、`hidden` 0.0365、`predecessor` 0.0284。TP 下使用与训练端相同的全词表 Top-K，以保持截断边界并列候选的选择一致。另用 CUDA Graph 检查了 `hidden` 和 `predecessor` 的前缀复用，两者均命中 1,664 个前缀 token。旧版无 selector 的 step 14200 完成了七步推理。
