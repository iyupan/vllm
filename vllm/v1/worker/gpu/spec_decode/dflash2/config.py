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
        steps = config.block_size - 1
        if spec.num_speculative_tokens != steps:
            raise ValueError(f"Residual DMTP requires {steps} speculative tokens.")
