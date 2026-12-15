# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dataset loaders for native single-pass acceptance benchmarks."""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pybase64 as base64

LEGACY_TASKS_JSON = Path(
    "/extra_panyu/output_text_pz/spec-suite-p08-k100-hnEIs92e/inputs/tasks.json"
)
BENCH_DATA_ROOT = Path("/extra_panyu/benchmark/data")
LCBV6_DIR = BENCH_DATA_ROOT / "lcbv6"
PREPARED_DIR = BENCH_DATA_ROOT / "prepared"
SWE_REPLAY_JSONL = (
    BENCH_DATA_ROOT / "swe_replay" / "DeepSWE-Agent-Kimi-K2-Trajectories-2.8K.jsonl"
)

SUITES: dict[str, tuple[str, ...]] = {
    "core4": ("aime25", "gpqa", "gsm8k", "mtbench"),
    "coding_tools": ("lcbv6", "swebench_replay", "tau_airline", "tau_retail"),
    "all": (
        "aime25",
        "gpqa",
        "gsm8k",
        "mtbench",
        "lcbv6",
        "swebench_replay",
        "tau_airline",
        "tau_retail",
    ),
}

DATASET_TITLES: dict[str, str] = {
    "aime25": "AIME25",
    "gpqa": "GPQA Diamond",
    "gsm8k": "GSM8K",
    "mtbench": "MT-Bench",
    "lcbv6": "LiveCodeBench v6",
    "swebench_replay": "SWE-bench Replay",
    "swebench_issue_only": "SWE-bench Verified (Issue)",
    "tau_airline": "τ-bench Airline",
    "tau_retail": "τ-bench Retail",
}

TAU_DATASETS = frozenset({"tau_airline", "tau_retail"})


@dataclass
class TaskItem:
    """One benchmark sample in unified chat-messages format."""

    index: int
    task_id: str
    dataset: str
    messages: list[dict[str, str]]
    expected: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _decode_lcb_private_tests(raw: str) -> list[dict[str, Any]]:
    """Decode LiveCodeBench private_test_cases (JSON or base64-zlib payload)."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    try:
        raw_bytes = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        text = raw_bytes.decode("utf-8", errors="ignore")
        lo, hi = text.find("["), text.rfind("]")
        if lo == -1 or hi == -1 or hi <= lo:
            return []
        decoded = json.loads(text[lo : hi + 1])
        if isinstance(decoded, list):
            return decoded
    except Exception:
        return []
    return []


def _format_lcb_prompt(row: dict[str, Any]) -> str:
    """Build standard LiveCodeBench coding prompt without leaking tests."""
    content = row["question_content"].strip()
    starter = (row.get("starter_code") or "").strip()
    if starter:
        return (
            f"{content}\n\n"
            "Complete the following Python starter code inside a single "
            "```python ... ``` code block:\n"
            f"```python\n{starter}\n```"
        )
    return (
        f"{content}\n\n"
        "Write a complete Python 3 program that reads from standard input and "
        "writes to standard output, enclosed in a single ```python ... ``` "
        "code block."
    )


def _load_core4(dataset: str) -> list[TaskItem]:
    assert LEGACY_TASKS_JSON.exists(), f"Missing {LEGACY_TASKS_JSON}"
    raw = json.loads(LEGACY_TASKS_JSON.read_text())[dataset]
    return [
        TaskItem(
            index=i,
            task_id=f"{dataset}:{i:04d}",
            dataset=dataset,
            messages=[{"role": "user", "content": prompt}],
            expected=gold,
        )
        for i, (prompt, gold) in enumerate(raw)
    ]


def _load_lcbv6(
    *, include_private_tests: bool = False, max_samples: int | None = None
) -> list[TaskItem]:
    files = (
        "test.jsonl",
        "test2.jsonl",
        "test3.jsonl",
        "test4.jsonl",
        "test5.jsonl",
        "test6.jsonl",
    )
    items: list[TaskItem] = []
    idx = 0
    for fn in files:
        path = LCBV6_DIR / fn
        assert path.exists(), f"Missing LiveCodeBench file {path}"
        with path.open() as f:
            for line in f:
                if max_samples is not None and idx >= max_samples:
                    return items
                row = json.loads(line)
                public_tests = json.loads(row["public_test_cases"])
                private_tests = (
                    _decode_lcb_private_tests(row.get("private_test_cases", ""))
                    if include_private_tests
                    else []
                )
                meta = json.loads(row["metadata"]) if row.get("metadata") else {}
                items.append(
                    TaskItem(
                        index=idx,
                        task_id=f"{row.get('platform', 'lcb')}:{row['question_id']}",
                        dataset="lcbv6",
                        messages=[{"role": "user", "content": _format_lcb_prompt(row)}],
                        expected={
                            "public_tests": public_tests,
                            "private_tests": private_tests,
                            "func_name": meta.get("func_name"),
                            "starter_code": row.get("starter_code") or "",
                        },
                        metadata={
                            "platform": row.get("platform"),
                            "difficulty": row.get("difficulty"),
                            "question_title": row.get("question_title"),
                        },
                    )
                )
                idx += 1
    return items


def _load_swebench_replay(
    *,
    num_samples: int = 200,
    seed: int = 42,
    min_chars: int = 4000,
    max_chars: int = 100000,
) -> list[TaskItem]:
    """Deterministically sample multi-turn SWE-agent prefixes for replay."""
    assert SWE_REPLAY_JSONL.exists(), f"Missing {SWE_REPLAY_JSONL}"
    candidates: list[tuple[int, int, list[dict[str, str]], int]] = []
    with SWE_REPLAY_JSONL.open() as f:
        for traj_idx, line in enumerate(f):
            msgs = json.loads(line).get("messages", [])
            # Collect valid prefixes ending with a user/tool observation before
            # an assistant turn, spanning varied multi-turn depths.
            running_chars = 0
            valid_cuts: list[tuple[int, int]] = []
            for m_idx, msg in enumerate(msgs):
                running_chars += len(msg.get("content") or "")
                if (
                    m_idx >= 3
                    and msg.get("role") == "user"
                    and m_idx + 1 < len(msgs)
                    and msgs[m_idx + 1].get("role") == "assistant"
                    and min_chars <= running_chars <= max_chars
                ):
                    valid_cuts.append((m_idx + 1, running_chars))
            if valid_cuts:
                # Pick one representative mid/late turn per trajectory so every
                # sample comes from a distinct repository/issue.
                pick_pos = (traj_idx * 7 + 3) % len(valid_cuts)
                cut_len, chars = valid_cuts[pick_pos]
                prefix = [
                    {"role": m["role"], "content": m.get("content") or ""}
                    for m in msgs[:cut_len]
                ]
                candidates.append((traj_idx, cut_len, prefix, chars))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[:num_samples]
    return [
        TaskItem(
            index=i,
            task_id=f"swe_replay:traj{traj_idx:04d}_turn{cut_len}",
            dataset="swebench_replay",
            messages=prefix,
            expected=None,
            metadata={"traj_idx": traj_idx, "prefix_messages": cut_len, "chars": chars},
        )
        for i, (traj_idx, cut_len, prefix, chars) in enumerate(selected)
    ]


def _load_swebench_issue_only(max_samples: int | None = None) -> list[TaskItem]:
    path = PREPARED_DIR / "swebench_verified_issue_only.jsonl"
    assert path.exists(), f"Missing {path}"
    items: list[TaskItem] = []
    with path.open() as f:
        for idx, line in enumerate(f):
            if max_samples is not None and idx >= max_samples:
                break
            row = json.loads(line)
            items.append(
                TaskItem(
                    index=idx,
                    task_id=row["id"],
                    dataset="swebench_issue_only",
                    messages=row["messages"],
                    expected=None,
                    metadata={"category": row.get("category")},
                )
            )
    return items


def load_dataset_items(
    dataset: str,
    *,
    max_samples: int | None = None,
    swe_replay_samples: int = 200,
    lcb_include_private: bool = False,
    seed: int = 42,
) -> list[TaskItem]:
    """Load items for a non-interactive dataset (core4, lcbv6, swebench_*)."""
    if dataset in ("aime25", "gpqa", "gsm8k", "mtbench"):
        items = _load_core4(dataset)
    elif dataset == "lcbv6":
        items = _load_lcbv6(
            include_private_tests=lcb_include_private,
            max_samples=max_samples,
        )
    elif dataset == "swebench_replay":
        n = min(swe_replay_samples, max_samples) if max_samples else swe_replay_samples
        items = _load_swebench_replay(num_samples=n, seed=seed)
    elif dataset == "swebench_issue_only":
        items = _load_swebench_issue_only(max_samples=max_samples)
    else:
        raise ValueError(f"Unsupported static dataset: {dataset!r}")

    return items[:max_samples] if max_samples is not None else items


def resolve_datasets(spec: list[str]) -> list[str]:
    """Expand suite aliases ('core4', 'coding_tools', 'all') into dataset names."""
    out: list[str] = []
    for name in spec:
        expanded = SUITES.get(name, (name,))
        for ds in expanded:
            if ds not in DATASET_TITLES:
                raise ValueError(
                    f"Unknown dataset or suite {ds!r}. "
                    f"Valid suites: {sorted(SUITES)}, "
                    f"datasets: {sorted(DATASET_TITLES)}"
                )
            if ds not in out:
                out.append(ds)
    return out
