# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSpec's two-anchor Qwen residual DMTP draft."""

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import MLAAttention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.v1.worker.gpu.spec_decode.dflash2.config import (
    DMTPMLASpeculatorConfig,
    DMTPResidualSpeculatorConfig,
    DMTPSWASpeculatorConfig,
)

from .qwen3 import Qwen3MLP
from .qwen3_dflash import make_attention_sink
from .qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    DFlash2Qwen3Model,
    DFlashGroupedConv,
)
from .utils import maybe_prefix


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
        self.layout = getattr(self.config, "layout", "original")
        self.mtp_prefix_conditioner: MTPPrefixConditioner | None
        self.prev_norm: RMSNorm | None
        self.emb_norm: RMSNorm | None
        self.prev_proj: nn.Linear | None
        if self.layout == "hidden":
            hidden = self.config.hidden_size
            self.mtp_prefix_conditioner = None
            self.prev_norm = RMSNorm(hidden, eps=self.config.rms_norm_eps)
            self.emb_norm = RMSNorm(hidden, eps=self.config.rms_norm_eps)
            self.prev_proj = nn.Linear(2 * hidden, hidden, bias=False)
        else:
            self.mtp_prefix_conditioner = MTPPrefixConditioner(self.config)
            self.prev_norm = None
            self.emb_norm = None
            self.prev_proj = None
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
        buf_shape = (
            vllm_config.scheduler_config.max_num_seqs,
            self.config.hidden_size,
        )
        buf_dtype = vllm_config.model_config.dtype
        self.register_buffer(
            "mtp_prefix_hidden",
            torch.zeros(buf_shape, dtype=buf_dtype),
            persistent=False,
        )
        self.register_buffer(
            "prev_projected",
            torch.zeros(buf_shape, dtype=buf_dtype),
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
        if self.model.layout == "hidden":
            block = self.config.block_size
            hidden_size = inputs_embeds.shape[-1]
            blocks = inputs_embeds.view(-1, block, hidden_size)
            num_reqs = blocks.shape[0]
            pair_hidden = torch.stack(
                (self.prev_projected[:num_reqs], self.mtp_prefix_hidden[:num_reqs]),
                dim=1,
            )
            pair_emb = blocks[:, :2]
            assert self.model.prev_norm is not None
            assert self.model.emb_norm is not None
            assert self.model.prev_proj is not None
            fused = self.model.prev_proj(
                torch.cat(
                    (
                        self.model.prev_norm(pair_hidden.reshape(-1, hidden_size)),
                        self.model.emb_norm(pair_emb.reshape(-1, hidden_size)),
                    ),
                    dim=-1,
                )
            ).view(num_reqs, 2, hidden_size)
            blocks[:, :2].copy_(fused)
        else:
            assert self.model.mtp_prefix_conditioner is not None
            t1 = inputs_embeds[1 :: self.config.block_size]
            t1.add_(
                self.model.mtp_prefix_conditioner(self.mtp_prefix_hidden[: t1.shape[0]])
            )
        inputs_embeds = self.model.slot_input_norm(inputs_embeds)
        return self.model(input_ids, positions, inputs_embeds)


class QwenDMTPSWAForCausalLM(QwenDMTPResidualForCausalLM):
    speculator_config_class = DMTPSWASpeculatorConfig


class KVCompression(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        rms_norm_eps: float,
        *,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.kv_lora_rank = kv_lora_rank
        self.down = ReplicatedLinear(
            hidden_size,
            kv_lora_rank + qk_rope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "down"),
            return_bias=False,
        )
        self.norm = RMSNorm(kv_lora_rank, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        packed = self.down(hidden_states)
        kv_c_normed = self.norm(packed[..., : self.kv_lora_rank].contiguous())
        k_pe = packed[..., self.kv_lora_rank :].contiguous()
        return kv_c_normed, k_pe


class DMTPMLAAttention(nn.Module):
    """Per-layer MLA attention for DeepSpec's QwenDMTPMLAModel."""

    def __init__(
        self,
        *,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_name = prefix
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.scaling = self.qk_head_dim**-0.5
        self.causal = False
        # Anchor-relative SWA: each of the `block_size` draft slots attends to
        # the last `context_window` context tokens plus all `block_size` slots.
        self.sliding_window = config.context_window + config.block_size

        self.q_down = ReplicatedLinear(
            self.hidden_size,
            self.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_down",
            return_bias=False,
        )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_up = ColumnParallelLinear(
            self.q_lora_rank,
            self.total_num_heads * self.qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_up",
            return_bias=False,
        )
        self.slot_kv = KVCompression(
            self.hidden_size,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            config.rms_norm_eps,
            quant_config=quant_config,
            prefix=f"{prefix}.slot_kv",
        )
        self.kv_up = ColumnParallelLinear(
            self.kv_lora_rank,
            self.total_num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_up",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            return_bias=False,
        )
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=getattr(config, "is_neox_style", True),
            rope_parameters=config.rope_parameters,
        )
        self.attention_sink_bias = make_attention_sink(self.num_heads)
        self.attn = MLAAttention(
            num_heads=self.num_heads,
            scale=self.scaling,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            kv_b_proj=self.kv_up,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            non_causal_multi_token_decode=True,
            sliding_window=self.sliding_window,
            sinks=self.attention_sink_bias,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_up(self.q_norm(self.q_down(hidden_states))).view(
            -1, self.num_heads, self.qk_head_dim
        )
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kv_c_normed, k_pe = self.slot_kv(hidden_states)
        q_pe, k_pe = self.rotary_emb(
            positions, q_pe.contiguous(), k_pe.unsqueeze(1).contiguous()
        )
        q = torch.cat((q_nope, q_pe), dim=-1)
        attn_out = self.attn(
            q,
            kv_c_normed,
            k_pe,
            output_shape=(hidden_states.shape[0], self.num_heads * self.v_head_dim),
        )
        return self.o_proj(attn_out)


class DMTPMLADecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        config,
        layer_idx: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = DMTPMLAAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        draft_config = config.dflash_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        conv_args = dict(
            hidden_size=config.hidden_size,
            taps=int(draft_config["conv_kernel_size"]),
            group_size=int(draft_config["conv_group_size"]),
            block_size=speculative_config.num_speculative_tokens,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=quant_config,
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "attention_conv")
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=maybe_prefix(prefix, "mlp_conv")
        )
        self.attention_output_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp_output_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states = self.attention_output_norm(
            self.attention_conv.finish(hidden_states, coefficients)
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_output_norm(
            self.mlp_conv.finish(hidden_states, coefficients)
        )
        return hidden_states, residual


class DMTPMLAModel(DMTPResidualModel):
    decoder_layer_cls = DMTPMLADecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id=0, prefix=""):
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        self.context_kv = KVCompression(
            self.config.hidden_size,
            self.config.kv_lora_rank,
            self.config.qk_rope_head_dim,
            self.config.rms_norm_eps,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "context_kv"),
        )

    def _build_fused_kv_buffers(self) -> None:
        attn0 = self.layers[0].self_attn
        self._rope_head_size = attn0.rotary_emb.head_size
        self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
        self._rope_is_neox = attn0.rotary_emb.is_neox_style
        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        normed = self.hidden_norm(context_states)
        kv_c_normed, k_pe = self.context_kv(normed)
        k_pe = k_pe.unsqueeze(1).contiguous()
        cos_sin_cache = self._rope_cos_sin_cache
        if cos_sin_cache.dtype != k_pe.dtype:
            cos_sin_cache = cos_sin_cache.to(dtype=k_pe.dtype)
        ops.rotary_embedding(
            context_positions,
            k_pe,
            None,
            self._rope_head_size,
            cos_sin_cache,
            self._rope_is_neox,
        )
        if context_slot_mapping is None:
            return
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i, attn in enumerate(self._attn_layers):
            slot_mapping = (
                context_slot_mapping[i] if per_layer else context_slot_mapping
            )
            if slot_mapping is None:
                continue
            attn.impl.do_kv_cache_update(
                kv_c_normed,
                k_pe,
                attn.kv_cache,
                slot_mapping,
                attn.kv_cache_dtype,
                attn._k_scale,
            )


class QwenDMTPMLAForCausalLM(QwenDMTPResidualForCausalLM):
    speculator_config_class = DMTPMLASpeculatorConfig
    model_cls = DMTPMLAModel
