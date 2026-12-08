# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSpec DMTP7 parallel draft with successor-conditioned context."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Qwen3Config

from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.worker.gpu.spec_decode.dspark.config import DMTP7SpeculatorConfig

from .qwen3_dflash import DFlashQwen3DecoderLayer
from .qwen3_dflash2 import CANDIDATE_SELECTOR_WEIGHTS, CandidateSelector
from .qwen3_dspark import Qwen3DSparkForCausalLM, Qwen3DSparkModel
from .utils import maybe_prefix


class SlotConv(nn.Module):
    """Causal depthwise filters whose dynamic coefficients reset per block."""

    def __init__(self, config: Qwen3Config):
        super().__init__()
        hidden = config.hidden_size
        self.width = config.block_size
        self.taps = config.conv_kernel_size
        self.group_size = config.conv_group_size
        if min(self.width, self.taps, self.group_size) < 1 or hidden % self.group_size:
            raise ValueError("Invalid DMTP7 convolution dimensions")
        self.groups = hidden // self.group_size
        self.base_kernel = nn.Parameter(torch.empty(2, self.taps, hidden))
        self.delta_weight = nn.Parameter(
            torch.empty(2 * self.taps * self.groups, hidden)
        )

    def _filter(
        self, states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        blocks = states.reshape(-1, self.width, self.groups, self.group_size)
        kernel = self.base_kernel[side].view(self.taps, self.groups, self.group_size)
        out = blocks * (kernel[0] + delta[:, :, 0, :, None])
        for tap in range(1, min(self.taps, self.width)):
            update = blocks[:, :-tap] * (kernel[tap] + delta[:, tap:, tap, :, None])
            out = out + F.pad(update, (0, 0, 0, 0, tap, 0))
        return out.reshape_as(states)

    def prepare(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = F.linear(states, self.delta_weight).reshape(
            -1, self.width, 2, self.taps, self.groups
        )
        return self._filter(states, delta[:, :, 0], 0), delta[:, :, 1]

    def finish(self, states: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return self._filter(states, delta, 1)


class DMTP7DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(self, vllm_config: VllmConfig, *, config: Qwen3Config, **kwargs):
        super().__init__(vllm_config, config=config, **kwargs)
        self.attention_conv = SlotConv(config)
        self.mlp_conv = SlotConv(config)
        self.attention_output_norm: nn.Module = nn.Identity()
        self.mlp_output_norm: nn.Module = nn.Identity()
        if getattr(config, "sandwich_norm", False):
            self.attention_output_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp_output_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is not None:
            hidden_states = hidden_states + residual
        prepared, delta = self.attention_conv.prepare(
            self.input_layernorm(hidden_states)
        )
        update = self.self_attn(positions=positions, hidden_states=prepared)
        residual = hidden_states + self.attention_output_norm(
            self.attention_conv.finish(update, delta)
        )
        prepared, delta = self.mlp_conv.prepare(self.post_attention_layernorm(residual))
        update = self.mlp_output_norm(self.mlp_conv.finish(self.mlp(prepared), delta))
        return update, residual


class Qwen3DMTP7Model(Qwen3DSparkModel):
    decoder_layer_cls = DMTP7DecoderLayer
    hf_to_vllm_mapper = Qwen3DSparkModel.hf_to_vllm_mapper | CANDIDATE_SELECTOR_WEIGHTS

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", **kwargs):
        super().__init__(vllm_config=vllm_config, prefix=prefix, **kwargs)
        config = self.config
        hidden = config.hidden_size
        if getattr(config, "use_selector", False):
            with set_model_tag("dmtp7_candidate_selector"):
                self.candidate_selector = CandidateSelector(
                    hidden_size=hidden,
                    vocab_size=config.vocab_size,
                    rank=config.selector_rank,
                    top_k=config.selector_top_k,
                    params_dtype=vllm_config.model_config.dtype,
                    prefix=maybe_prefix(prefix, "candidate_selector"),
                )
        self.prev_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.emb_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.prev_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.slot_input_norm = (
            RMSNorm(hidden, eps=config.rms_norm_eps)
            if getattr(config, "slot_input_norm", False)
            else nn.Identity()
        )
        self.register_buffer(
            "anchors",
            torch.zeros(
                vllm_config.scheduler_config.max_num_seqs,
                hidden,
                dtype=vllm_config.model_config.dtype,
            ),
            persistent=False,
        )

    def fuse_context(
        self, projected: torch.Tensor, successors: torch.Tensor
    ) -> torch.Tensor:
        tokens = self.emb_norm(self.embed_tokens(successors))
        return self.prev_proj(torch.cat((self.prev_norm(projected), tokens), dim=-1))

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        slots = super().embed_input_ids(input_ids)
        anchors = slots[:: self.config.block_size]
        anchors.copy_(self.anchors[: anchors.shape[0]])
        return self.slot_input_norm(slots)


class Qwen3DMTP7ForCausalLM(Qwen3DSparkForCausalLM):
    speculator_config_class = DMTP7SpeculatorConfig
    model_cls = Qwen3DMTP7Model
