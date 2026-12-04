# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable

import torch

from . import Qwen3_5MTP


class Qwen3MTP7(Qwen3_5MTP):
    """DeepSpec's single native Qwen MTP layer, reused across draft steps."""

    has_own_embed_tokens = True
    has_own_lm_head = True
    checkpoint_modules = {
        "prev_proj": "mtp.fc",
        "emb_norm": "mtp.pre_fc_norm_embedding",
        "prev_norm": "mtp.pre_fc_norm_hidden",
        "input_norm": "mtp.layers.0.input_layernorm",
        "attention": "mtp.layers.0.self_attn",
        "mlp_norm": "mtp.layers.0.post_attention_layernorm",
        "mlp": "mtp.layers.0.mlp",
        "output_norm": "mtp.norm",
        "embed_tokens": "model.embed_tokens",
        "lm_head": "lm_head",
    }

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        # This standalone checkpoint contains only draft parameters.
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def native_weights():
            for name, weight in weights:
                module, suffix = name.split(".", 1)
                yield f"{self.checkpoint_modules[module]}.{suffix}", weight

        return super().load_weights(native_weights())
