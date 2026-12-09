# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSpec's two-anchor Qwen residual DMTP draft."""

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DMTPResidualSpeculatorConfig

from .qwen3_dflash2 import DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model


class MTPPrefixConditioner(nn.Module):
    def __init__(self, config):
        super().__init__()
        rank = config.mtp_prefix_rank
        self.eps = config.rms_norm_eps
        self.down = nn.Linear(config.hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, config.hidden_size, bias=False)
        self.activation = {"none": nn.Identity, "silu": nn.SiLU}[
            getattr(config, "mtp_prefix_activation", "none")
        ]()

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        x = hidden.float()
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return self.up(self.activation(self.down(normalized.to(hidden.dtype))))


class DMTPResidualModel(DFlash2Qwen3Model):
    def __init__(self, *, vllm_config: VllmConfig, start_layer_id=0, prefix=""):
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        self.mtp_prefix_conditioner = MTPPrefixConditioner(self.config)
        self.slot_input_norm = (
            RMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
            if getattr(self.config, "slot_input_norm", False)
            else nn.Identity()
        )


class QwenDMTPResidualForCausalLM(DFlash2Qwen3ForCausalLM):
    speculator_config_class = DMTPResidualSpeculatorConfig
    model_cls = DMTPResidualModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.register_buffer(
            "mtp_prefix_hidden",
            torch.zeros(
                vllm_config.scheduler_config.max_num_seqs, self.config.hidden_size
            ),
            persistent=False,
        )

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        t1 = inputs_embeds[1 :: self.config.block_size]
        t1.add_(
            self.model.mtp_prefix_conditioner(self.mtp_prefix_hidden[: t1.shape[0]])
        )
        inputs_embeds = self.model.slot_input_norm(inputs_embeds)
        return self.model(input_ids, positions, inputs_embeds)
