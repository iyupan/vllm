# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative decoding metrics splitting and conservation verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PhaseStats:
    """Aggregated speculative decoding statistics for one phase or dataset."""

    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    tokens: int = 0
    seconds: float = 0.0
    positions: list[int] = field(default_factory=list)

    @classmethod
    def empty(cls, num_spec_tokens: int) -> PhaseStats:
        return cls(positions=[0] * num_spec_tokens)

    @classmethod
    def combine(cls, parts: list[PhaseStats]) -> PhaseStats:
        if not parts:
            return cls()
        k = len(parts[0].positions)
        return cls(
            rounds=sum(p.rounds for p in parts),
            proposed=sum(p.proposed for p in parts),
            accepted=sum(p.accepted for p in parts),
            tokens=sum(p.tokens for p in parts),
            seconds=sum(p.seconds for p in parts),
            positions=[sum(p.positions[i] for p in parts) for i in range(k)],
        )

    def add_step(self, accepted: int, drafted: int) -> None:
        self.rounds += 1
        self.proposed += drafted
        self.accepted += accepted
        for pos in range(min(accepted, len(self.positions))):
            self.positions[pos] += 1

    def check(self) -> None:
        k = len(self.positions)
        assert self.rounds >= 0, f"negative rounds: {self.rounds}"
        assert sorted(self.positions, reverse=True) == self.positions, self.positions
        if k > 0:
            assert 0 <= self.positions[-1] <= self.positions[0] <= self.rounds
        assert sum(self.positions) == self.accepted
        assert 0 <= self.accepted <= self.proposed <= k * self.rounds

    @property
    def length(self) -> float:
        if self.rounds == 0:
            return 0.0
        return 1.0 + self.accepted / self.rounds

    @property
    def speed(self) -> float:
        if self.seconds <= 0:
            return 0.0
        return self.tokens / self.seconds

    @property
    def acceptance_rates(self) -> list[float]:
        if self.rounds == 0:
            return [0.0] * len(self.positions)
        return [v / self.rounds for v in self.positions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "tokens": self.tokens,
            "seconds": self.seconds,
            "positions": list(self.positions),
            "length": self.length,
            "speed": self.speed,
            "acceptance_rates": self.acceptance_rates,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhaseStats:
        return cls(
            rounds=int(data["rounds"]),
            proposed=int(data["proposed"]),
            accepted=int(data["accepted"]),
            tokens=int(data["tokens"]),
            seconds=float(data.get("seconds", 0.0)),
            positions=[int(v) for v in data["positions"]],
        )


def find_marker_end(token_ids: list[int], marker_ids: list[int]) -> int | None:
    """Return the token index immediately after the first occurrence of marker_ids."""
    if not marker_ids:
        return None
    m = len(marker_ids)
    for idx in range(len(token_ids) - m + 1):
        if token_ids[idx : idx + m] == marker_ids:
            return idx + m
    return None


def split_request_spec_metrics(
    token_ids: list[int],
    marker_ids: list[int] | None,
    per_step_accepted: list[int],
    per_step_drafted: list[int],
    num_spec_tokens: int,
    *,
    thinking_enabled: bool = True,
) -> tuple[int | None, PhaseStats, PhaseStats, PhaseStats]:
    """Split one request's detailed per-step spec metrics at the </think> boundary.

    In vLLM's speculative decoding loop, token 0 is emitted by prefill before
    the first verify step, and verify step ``s`` emits ``1 + accepted[s]``
    tokens (except possibly the final step when EOS truncates trailing drafts).

    Args:
        token_ids: Generated token IDs for the single-pass completion.
        marker_ids: Token IDs of the closing thinking marker (e.g. ``</think>``).
        per_step_accepted: Accepted draft counts per verify step.
        per_step_drafted: Proposed draft counts per verify step.
        num_spec_tokens: Configured speculative lookahead ``k``.
        thinking_enabled: Whether the request was run in thinking mode.

    Returns:
        Tuple of ``(split_token_idx, overall, thinking, response)``.

    """
    assert len(per_step_accepted) == len(per_step_drafted), (
        len(per_step_accepted),
        len(per_step_drafted),
    )
    overall = PhaseStats.empty(num_spec_tokens)
    thinking = PhaseStats.empty(num_spec_tokens)
    response = PhaseStats.empty(num_spec_tokens)

    split_idx = (
        find_marker_end(token_ids, marker_ids)
        if thinking_enabled and marker_ids
        else None
    )
    total_tokens = len(token_ids)
    overall.tokens = total_tokens
    if not thinking_enabled:
        response.tokens = total_tokens
    elif split_idx is None:
        thinking.tokens = total_tokens
    else:
        thinking.tokens = split_idx
        response.tokens = total_tokens - split_idx

    tok_cursor = 1  # token 0 comes from prefill
    for acc, drf in zip(per_step_accepted, per_step_drafted, strict=True):
        overall.add_step(acc, drf)
        if not thinking_enabled:
            response.add_step(acc, drf)
        elif split_idx is None or tok_cursor < split_idx:
            thinking.add_step(acc, drf)
        else:
            response.add_step(acc, drf)
        tok_cursor += 1 + acc

    return split_idx, overall, thinking, response


def assert_engine_conservation(
    per_request_overall: PhaseStats,
    engine_before: tuple[float, float, float, list[float]],
    engine_after: tuple[float, float, float, list[float]],
) -> None:
    """Verify summed per-request metrics exactly match Prometheus engine deltas."""
    eng_rounds = int(round(engine_after[0] - engine_before[0]))
    eng_proposed = int(round(engine_after[1] - engine_before[1]))
    eng_accepted = int(round(engine_after[2] - engine_before[2]))
    eng_positions = [
        int(round(b - a))
        for a, b in zip(engine_before[3], engine_after[3], strict=True)
    ]
    assert per_request_overall.rounds == eng_rounds, (
        f"rounds mismatch: per_req={per_request_overall.rounds} vs engine={eng_rounds}"
    )
    assert per_request_overall.proposed == eng_proposed, (
        f"proposed mismatch: per_req={per_request_overall.proposed} "
        f"vs engine={eng_proposed}"
    )
    assert per_request_overall.accepted == eng_accepted, (
        f"accepted mismatch: per_req={per_request_overall.accepted} "
        f"vs engine={eng_accepted}"
    )
    assert per_request_overall.positions == eng_positions, (
        f"positions mismatch: per_req={per_request_overall.positions} "
        f"vs engine={eng_positions}"
    )
