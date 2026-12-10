# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy

import torch

from vllm.compilation.backends import set_model_tag
from vllm.config import SpeculativeConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator


class DMTPResidualSpeculator(DFlash2Speculator):
    """Sample T1 with native causal MTP, then condition the parallel suffix on it."""

    _speculator_name = "Residual DMTP"
    first_candidate_step = 1

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self.is_hidden_layout = (
            getattr(self.draft_model_config.hf_config, "layout", "original") == "hidden"
        )
        if self.is_hidden_layout:
            self.num_query_per_req = self.num_speculative_steps
            self.sample_from_anchor = True
            self._num_rejected = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
        self.context_successors: torch.Tensor = torch.zeros_like(
            self.input_buffers.input_ids
        )

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        if not self.is_hidden_layout:
            return
        assert num_rejected is not None
        ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
        indices = (ends - 1).clamp(0, self.hidden_states.shape[0] - 1).long()
        self.model.prev_projected[:num_reqs].copy_(self.hidden_states[indices])

    def load_draft_model(self, target_model, target_attn_layer_names):
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        config = copy.copy(self.vllm_config.model_config)
        config.hf_config = SpeculativeConfig.hf_config_override(
            copy.deepcopy(config.hf_config)
        )
        config.model_arch_config = config.get_model_arch_config()
        with set_model_tag("dmtp_native_prefix"):
            self.native = get_model(
                vllm_config=self.vllm_config, model_config=config, prefix="dmtp_native"
            )
        target = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        self.native.model.embed_tokens = target.model.embed_tokens
        self.native.lm_head = target.lm_head
        self.native_layer = self.native.model.layers[0].self_attn.attn.layer_name
        return draft

    def compute_draft_logits(self, hidden_states, spec_step_idx):
        return self.native.compute_logits(hidden_states).float()

    def get_draft_top_tokens(self, hidden_states, spec_step_idx):
        return self.native.get_top_tokens(hidden_states)

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        self.native_group = next(
            group
            for groups in self.attn_groups
            for group in groups
            if self.native_layer in group.layer_names
        )
        self.native_slot_row = self.draft_kv_cache_group_ids.index(
            self.native_group.kv_cache_group_id
        )

    def prepare_native_prefix(
        self, input_batch, last_hidden_states, num_rejected, num_reqs, *, use_cache
    ):
        n = input_batch.num_tokens
        slots = None
        attn_metadata = None
        if use_cache:
            # The native layer reads the causal target batch. The suffix will
            # reuse the same block tables with a different query layout and mask.
            group = self.native_group
            ctx_slots = self._context_slot_mappings[self.native_slot_row, :n]
            lengths = input_batch.seq_lens_cpu_upper_bound[:num_reqs]
            offsets = input_batch.query_start_loc_np[: num_reqs + 1]
            common = CommonAttentionMetadata(
                query_start_loc=input_batch.query_start_loc[: num_reqs + 1],
                query_start_loc_cpu=torch.from_numpy(offsets),
                seq_lens=input_batch.seq_lens[:num_reqs],
                seq_lens_cpu_upper_bound=lengths,
                num_reqs=num_reqs,
                num_actual_tokens=n,
                max_query_len=int((offsets[1:] - offsets[:-1]).max()),
                max_seq_len=int(lengths.max()),
                block_table_tensor=self.block_tables.input_block_tables[
                    group.kv_cache_group_id
                ][:num_reqs],
                slot_mapping=ctx_slots,
                is_prefilling=torch.from_numpy(input_batch.is_prefilling_np[:num_reqs]),
                positions=input_batch.positions[:n],
                causal=True,
            )
            attn_metadata = {self.native_layer: group.build_metadata(common)}
            slots = {self.native_layer: ctx_slots}
        with set_forward_context(
            attn_metadata, self.vllm_config, num_tokens=n, slot_mapping=slots
        ):
            hidden = self.native(
                self.context_successors[:n],
                input_batch.positions[:n],
                last_hidden_states[:n],
            )
        # End of the accepted context in each packed request, before rejected rows.
        rows = (
            input_batch.query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs] - 1
        )
        prefix = hidden[rows.long()]
        self.model.mtp_prefix_hidden[:num_reqs].copy_(prefix)
        count = num_reqs * self.num_speculative_steps
        first = slice(0, count, self.num_speculative_steps)
        tokens = self.sample_draft(
            prefix,
            self.sample_pos[first] - 1,
            self.sample_idx_mapping[first].contiguous(),
            self.temperature,
            self.seeds,
            self.sample_col[first].contiguous(),
            self.draft_logits,
        )
        self.draft_tokens[:num_reqs, 0] = tokens
        self.input_buffers.input_ids[
            1 : num_reqs * self.num_query_per_req : self.num_query_per_req
        ] = tokens
