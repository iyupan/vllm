# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest import mock

import pytest
import torch
import torch.nn as nn
from transformers import AutoConfig, PreTrainedConfig

from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.load import LoadConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


def test_glm_mtp_defers_lm_head(default_vllm_config):
    from vllm.model_executor.models import deepseek_mtp
    from vllm.models.glm5next.common import mtp

    config = mock.MagicMock(
        hidden_size=16,
        rms_norm_eps=1e-5,
        index_topk=8,
        index_kpool=4,
    )
    vllm_config = mock.MagicMock()
    vllm_config.speculative_config.draft_model_config.hf_text_config = config
    vllm_config.scheduler_config.max_num_batched_tokens = 4

    with (
        mock.patch.object(mtp, "Glm5NextDecoderLayer", return_value=nn.Identity()),
        mock.patch.object(deepseek_mtp, "ParallelLMHead") as parallel_lm_head,
        mock.patch.object(mtp.current_platform, "device_type", "cpu"),
    ):
        layer = mtp.Glm5NextMultiTokenPredictorLayer(vllm_config, "model.layers.1")

    parallel_lm_head.assert_not_called()
    assert layer.shared_head.head is None


def _tiny_glm_mtp_config(model: str) -> PreTrainedConfig:
    config = AutoConfig.from_pretrained(model)
    shrink = dict(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        vocab_size=512,
    )
    moe = dict(
        moe_intermediate_size=128,
        first_k_dense_replace=0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
    )
    if model == "zai-org/GLM-OCR":
        config.text_config.update({**shrink, "num_key_value_heads": 1})
    elif model == "zai-org/GLM-4.5-Air":
        config.update({**shrink, **moe, "num_key_value_heads": 1, "head_dim": 128})
    else:
        config.update({**shrink, **moe, "num_key_value_heads": 2})
    return config


@pytest.mark.parametrize(
    "model", ["zai-org/GLM-4.5-Air", "zai-org/GLM-4.7-Flash", "zai-org/GLM-OCR"]
)
def test_glm_mtp_feeds_back_final_normed_hidden(
    dist_init, workspace_init, tmp_path, model
):
    """GLM MTP feeds the final-normed hidden into the next draft step (as
    DeepSeek and GLM-5 Next do) while keeping the logits input unchanged."""
    _tiny_glm_mtp_config(model).save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", max_model_len=256, dtype="bfloat16"
    )
    speculative_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=speculative_config,
        load_config=LoadConfig(load_format="dummy"),
    )
    with set_current_vllm_config(vllm_config):
        drafter = get_model(
            vllm_config=vllm_config, model_config=speculative_config.draft_model_config
        )
    (layer,) = drafter.model.layers.values()
    block_outputs = []
    layer.mtp_block.register_forward_hook(
        lambda module, args, out: block_outputs.append(out[0] + out[1])
    )

    num_tokens = 6
    positions = torch.arange(1, num_tokens + 1, device=DEVICE_TYPE)
    if model_config.uses_mrope:
        positions = positions.expand(3, num_tokens).contiguous()
    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        out = drafter(
            input_ids=torch.randint(0, 512, (num_tokens,), device=DEVICE_TYPE),
            positions=positions,
            hidden_states=torch.randn(
                num_tokens, 256, device=DEVICE_TYPE, dtype=torch.bfloat16
            ),
        )
    # Proposers use a single returned tensor for both logits and feedback.
    logits_hidden, feedback_hidden = out if isinstance(out, tuple) else (out, out)

    (pre_norm,) = block_outputs
    final_normed = layer.shared_head.norm(pre_norm)
    torch.testing.assert_close(feedback_hidden, final_normed)
    # compute_logits used to apply shared_head to the pre-norm sum itself.
    torch.testing.assert_close(logits_hidden, final_normed)


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        (None, False),
        ("ngram", False),
        ("mtp", True),
        ("eagle3", True),
        ("draft_model", True),
        ("dspark", False),
    ],
)
def test_deepseek_v4_mtp_hidden_buffer_skips_dspark(method, expected):
    """Only drafters that read DeepSeek V4's pre-hc_head residual get the
    buffer; DSpark drafts from the target's aux hidden states."""
    spec_config = None
    if method is not None:
        spec_config = SpeculativeConfig.__new__(SpeculativeConfig)
        object.__setattr__(spec_config, "method", method)
    assert needs_mtp_hidden_buffer(spec_config) is expected


def test_dmtp7_selector_accepts_token_at_tied_topk_boundary(tmp_path, vllm_runner):
    """Only the trained selector gives the target's token the winning score."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from vllm import SamplingParams

    hidden, vocab, rank, k = 64, 128, 16, 4
    config = Qwen3Config(
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=vocab,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )
    # Match the full-vocabulary torch.topk in training when all logits tie.
    expected = (
        torch.zeros(7, vocab, device=DEVICE_TYPE, dtype=torch.bfloat16)
        .topk(k)
        .indices[0, -1]
        .item()
    )
    target = Qwen3ForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        for name, param in target.named_parameters():
            param.fill_(1 if "norm" in name or "embed_tokens" in name else 0)
        target.lm_head.weight[expected].fill_(1)
    target.save_pretrained(tmp_path / "target")

    config.update(
        dict(
            architectures=["Qwen3DMTP7Model"],
            num_hidden_layers=1,
            layer_types=["full_attention"],
            block_size=7,
            target_layer_ids=[0],
            conv_kernel_size=1,
            conv_group_size=hidden,
            markov_rank=0,
            selector_top_k=k,
            selector_rank=rank,
            layout="predecessor",
            use_selector=True,
            mask_token_id=vocab - 1,
        )
    )
    config.save_pretrained(tmp_path / "draft")
    # Zero attention/MLP updates preserve the query embeddings in the residual.
    weights = {
        n.removeprefix("model."): v
        for n, v in target.state_dict().items()
        if not n.startswith("model.layers.1.")
    }
    weights["lm_head.weight"] = torch.zeros(vocab, hidden)
    weights.update(
        {
            "fc.weight": torch.eye(hidden),
            "prev_norm.weight": torch.ones(hidden),
            "emb_norm.weight": torch.ones(hidden),
            "hidden_norm.weight": torch.ones(hidden),
            "prev_proj.weight": torch.cat([torch.eye(hidden)] * 2, dim=1),
            "selector.predecessor.weight": torch.ones(vocab, rank),
            "selector.successor.weight": torch.zeros(vocab, rank),
            "selector.projection.weight": torch.ones(rank, hidden),
        }
    )
    weights["selector.successor.weight"][expected].fill_(1)
    for branch in ("attention_conv", "mlp_conv"):
        weights[f"layers.0.{branch}.base_kernel"] = torch.ones(2, 1, hidden)
        weights[f"layers.0.{branch}.delta_weight"] = torch.zeros(2, hidden)
    save_file(
        {n: v.to(torch.bfloat16).contiguous() for n, v in weights.items()},
        tmp_path / "draft" / "model.safetensors",
    )
    with vllm_runner(
        str(tmp_path / "target"),
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        skip_tokenizer_init=True,
        enforce_eager=True,
        disable_log_stats=False,
        speculative_config=dict(
            method="dspark",
            model=str(tmp_path / "draft"),
            num_speculative_tokens=7,
            draft_sample_method="probabilistic",
            rejection_sample_method="block",
        ),
    ) as runner:
        (result,) = runner.llm.generate(
            [{"prompt_token_ids": [1, 2, 3]}],
            SamplingParams(
                temperature=0, max_tokens=20, ignore_eos=True, detokenize=False
            ),
        )
        assert result.outputs[0].token_ids == [expected] * 20
        counts = next(
            m.values
            for m in runner.llm.get_metrics()
            if m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"
        )
        assert counts[6] > 0
