# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    # Draft-side watermarking doesn't cover candidate-head drafting yet.
    supports_watermarking = False


class DMTPResidualSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.dmtp_residual.DMTPResidualSpeculator"
    )

    @classmethod
    def apply_options(cls, spec) -> None:
        config = spec.draft_model_config.hf_config
        if config.known_prefix_tokens != 2 or config.block_size < 3:
            raise ValueError("Residual DMTP requires two prefix slots and a suffix.")
        if config.context_window is not None:
            raise ValueError("Residual DMTP supports full-context checkpoints.")
        target = spec.target_model_config.hf_text_config
        if target.model_type != "qwen3_5_text" or not getattr(
            target, "mtp_num_hidden_layers", 0
        ):
            raise ValueError("Residual DMTP requires the dense Qwen3.5 native MTP.")
        layout = getattr(config, "layout", "original")
        if layout not in ("original", "hidden"):
            raise ValueError(
                f"Residual DMTP supports layout 'original' or 'hidden', got {layout!r}."
            )
        steps = config.block_size if layout == "hidden" else config.block_size - 1
        if spec.num_speculative_tokens != steps:
            raise ValueError(f"Residual DMTP requires {steps} speculative tokens.")

    @property
    def num_lookahead_tokens(self) -> int:
        config = self.spec_config.draft_model_config.hf_config
        if getattr(config, "layout", "original") == "hidden":
            return self.num_speculative_tokens
        return super().num_lookahead_tokens


class DMTPSWASpeculatorConfig(DMTPResidualSpeculatorConfig):
    @classmethod
    def apply_options(cls, spec) -> None:
        config = spec.draft_model_config.hf_config
        if config.known_prefix_tokens != 2 or config.block_size < 3:
            raise ValueError("DMTPSWA requires two prefix slots and a suffix.")
        if getattr(config, "layout", None) != "hidden":
            raise ValueError("DMTPSWA requires layout 'hidden'.")
        for flag in (
            "slot_input_norm",
            "sandwich_norm",
            "add_swa_attention_sink_bias",
        ):
            if not getattr(config, flag, False):
                raise ValueError(f"DMTPSWA requires {flag}=true.")
        layer_types = getattr(config, "layer_types", None) or []
        if (
            config.context_window is None
            or config.context_window < config.block_size
            or getattr(config, "sliding_window", None) != config.context_window
            or len(layer_types) != config.num_hidden_layers
            or any(lt != "sliding_attention" for lt in layer_types)
        ):
            raise ValueError(
                "DMTPSWA sliding-window checkpoints require "
                "sliding_attention layer_types and "
                "sliding_window == context_window >= block_size."
            )
        target = spec.target_model_config.hf_text_config
        if target.model_type != "qwen3_5_text" or not getattr(
            target, "mtp_num_hidden_layers", 0
        ):
            raise ValueError("DMTPSWA requires the dense Qwen3.5 native MTP.")
        if spec.num_speculative_tokens != config.block_size:
            raise ValueError(
                f"DMTPSWA requires {config.block_size} speculative tokens."
            )


class DMTPMLASpeculatorConfig(DMTPSWASpeculatorConfig):
    @classmethod
    def apply_options(cls, spec) -> None:
        super().apply_options(spec)
        config = spec.draft_model_config.hf_config
        for field in (
            "num_attention_heads",
            "q_lora_rank",
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            val = getattr(config, field, None)
            if type(val) is not int or val <= 0:
                raise ValueError(f"DMTPMLA requires a positive integer {field}.")
        if config.qk_rope_head_dim % 2 != 0:
            raise ValueError("DMTPMLA requires an even qk_rope_head_dim.")
        if getattr(config, "num_key_value_heads", None) != 1:
            raise ValueError("DMTPMLA requires num_key_value_heads == 1.")
        expected_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
        if getattr(config, "head_dim", expected_head_dim) != expected_head_dim:
            raise ValueError(
                "DMTPMLA requires head_dim == qk_nope_head_dim + qk_rope_head_dim."
            )
