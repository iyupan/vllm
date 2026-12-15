# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for scripts/acceptance_bench_ori."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.acceptance_bench_ori.datasets import (
    load_dataset_items,
    resolve_datasets,
)
from scripts.acceptance_bench_ori.export import (
    CSV_FILENAME,
    EXCEL_FILENAME,
    _import_openpyxl,
    export_all,
)
from scripts.acceptance_bench_ori.graders import (
    extract_gsm8k_answer,
    extract_python_code,
    grade_lcbv6,
    grade_response,
)
from scripts.acceptance_bench_ori.metrics import (
    PhaseStats,
    assert_engine_conservation,
    find_marker_end,
    split_request_spec_metrics,
)
from scripts.acceptance_bench_ori.tau_runner import (
    _import_tau_bench,
    _NoopUser,
    parse_tool_call,
)


def test_split_request_spec_metrics_closed_thinking() -> None:
    # token 0 from prefill, then 4 verify steps:
    # step 0 (acc=3, drafted=7) -> emits tokens 1..4 (tok_cursor starts at 1)
    # step 1 (acc=2, drafted=7) -> emits tokens 5..7 (tok_cursor=5, marker at [6,7])
    # step 2 (acc=4, drafted=7) -> emits tokens 8..12 (cursor=8 >= split -> resp)
    # step 3 (acc=1, drafted=7) -> emits tokens 13..14 (tok_cursor=13 -> resp)
    marker = [99, 100]
    token_ids = [10, 11, 12, 13, 14, 15, 99, 100, 20, 21, 22, 23, 24, 25, 26]
    assert find_marker_end(token_ids, marker) == 8

    split_idx, ov, th, re_s = split_request_spec_metrics(
        token_ids,
        marker,
        per_step_accepted=[3, 2, 4, 1],
        per_step_drafted=[7, 7, 7, 7],
        num_spec_tokens=7,
        thinking_enabled=True,
    )
    assert split_idx == 8
    ov.check()
    th.check()
    re_s.check()
    assert ov.rounds == 4
    assert ov.accepted == 10
    assert ov.tokens == len(token_ids)
    assert th.rounds == 2 and th.accepted == 5 and th.tokens == 8
    assert re_s.rounds == 2 and re_s.accepted == 5 and re_s.tokens == 7
    assert ov.positions == [a + b for a, b in zip(th.positions, re_s.positions)]


def test_split_request_spec_metrics_unclosed_and_non_thinking() -> None:
    token_ids = [1, 2, 3, 4, 5, 6]
    split_idx, ov, th, re_s = split_request_spec_metrics(
        token_ids,
        [99],
        per_step_accepted=[2, 2],
        per_step_drafted=[4, 4],
        num_spec_tokens=4,
        thinking_enabled=True,
    )
    assert split_idx is None
    assert th.rounds == 2 and th.tokens == 6
    assert re_s.rounds == 0 and re_s.tokens == 0
    assert ov.accepted == 4

    split_idx2, ov2, th2, re2 = split_request_spec_metrics(
        token_ids,
        [99],
        per_step_accepted=[2, 2],
        per_step_drafted=[4, 4],
        num_spec_tokens=4,
        thinking_enabled=False,
    )
    assert split_idx2 is None
    assert th2.rounds == 0 and th2.tokens == 0
    assert re2.rounds == 2 and re2.tokens == 6
    assert ov2.accepted == 4


def test_assert_engine_conservation() -> None:
    st = PhaseStats.empty(4)
    st.add_step(3, 4)
    st.add_step(1, 4)
    st.check()
    before = (10.0, 40.0, 20.0, [10.0, 5.0, 3.0, 2.0])
    after = (12.0, 48.0, 24.0, [12.0, 6.0, 4.0, 2.0])
    assert_engine_conservation(st, before, after)

    bad_after = (12.0, 48.0, 25.0, [12.0, 6.0, 4.0, 2.0])
    with pytest.raises(AssertionError, match="accepted mismatch"):
        assert_engine_conservation(st, before, bad_after)


def test_resolve_datasets() -> None:
    assert resolve_datasets(["core4"]) == ["aime25", "gpqa", "gsm8k", "mtbench"]
    assert resolve_datasets(["coding_tools"]) == [
        "lcbv6",
        "swebench_replay",
        "tau_airline",
        "tau_retail",
    ]
    assert len(resolve_datasets(["all"])) == 8
    assert resolve_datasets(["aime25", "core4"]) == [
        "aime25",
        "gpqa",
        "gsm8k",
        "mtbench",
    ]
    with pytest.raises(ValueError, match="Unknown dataset"):
        resolve_datasets(["nonexistent_ds"])


def test_load_local_datasets_smoke() -> None:
    for ds in (
        "aime25",
        "gpqa",
        "gsm8k",
        "mtbench",
        "lcbv6",
        "swebench_replay",
        "swebench_issue_only",
    ):
        items = load_dataset_items(ds, max_samples=2, swe_replay_samples=2, seed=42)
        assert len(items) == 2
        assert all(item.dataset == ds for item in items)
        assert all(item.messages for item in items)


def test_graders_gsm8k_and_lcbv6() -> None:
    assert extract_gsm8k_answer("Step 1... #### 1,234") == "1234"
    assert extract_gsm8k_answer("Therefore the answer is \\boxed{42}.") == "42"
    pred, ok = grade_response("gsm8k", "Final: #### 42.0", "42")
    assert pred == "42" and ok is True

    stdin_resp = (
        "Here is the solution:\n```python\n"
        "a, b = map(int, input().split())\nprint(a + b)\n```"
    )
    assert extract_python_code(stdin_resp) is not None
    label, ok_stdin = grade_lcbv6(
        stdin_resp,
        {
            "public_tests": [
                {"input": "2 3\n", "output": "5\n", "testtype": "stdin"},
                {"input": "10 20\n", "output": "30\n", "testtype": "stdin"},
            ],
            "private_tests": [],
            "func_name": None,
        },
        timeout=3.0,
    )
    assert ok_stdin is True and label == "pass 2/2"

    func_resp = (
        "```python\n"
        "class Solution:\n"
        "    def add(self, a, b):\n"
        "        return a + b\n"
        "```"
    )
    label_f, ok_func = grade_lcbv6(
        func_resp,
        {
            "public_tests": [
                {"input": "2\n3\n", "output": "5", "testtype": "functional"},
            ],
            "private_tests": [],
            "func_name": "add",
        },
        timeout=3.0,
    )
    assert ok_func is True and label_f == "pass 1/1"

    bad_label, ok_bad = grade_lcbv6(
        "```python\nprint(999)\n```",
        {
            "public_tests": [{"input": "1\n", "output": "2\n", "testtype": "stdin"}],
            "private_tests": [],
            "func_name": None,
        },
        timeout=3.0,
    )
    assert ok_bad is False and bad_label == "pass 0/1"


def test_tau_bench_parse_and_env() -> None:
    valid = {"get_user_details", "cancel_reservation", "book_flight"}
    param_types = {
        "book_flight": {"zip": "string", "baggages": "integer", "flights": "array"}
    }
    assert parse_tool_call(
        "<tool_call>\n<function=book_flight>\n"
        "<parameter=zip>\n01234\n</parameter>\n"
        "<parameter=baggages>\n2\n</parameter>\n"
        '<parameter=flights>\n["HAT001"]\n</parameter>\n'
        "</function>\n</tool_call>",
        valid,
        param_types,
    ) == ("book_flight", {"zip": "01234", "baggages": 2, "flights": ["HAT001"]})
    assert parse_tool_call(
        '<tool_call>\n{"name": "get_user_details", "arguments": {"user_id": "u1"}}\n'
        "</tool_call>",
        valid,
    ) == ("get_user_details", {"user_id": "u1"})
    assert parse_tool_call(
        '```json\n{"name": "cancel_reservation", "arguments": {"id": "r1"}}\n```',
        valid,
    ) == ("cancel_reservation", {"id": "r1"})
    assert parse_tool_call("Hello, how may I help you?", valid) is None
    assert (
        parse_tool_call(
            '<tool_call>{"name": "unknown", "arguments": {}}</tool_call>', valid
        )
        is None
    )

    AirlineEnv, RetailEnv, Action, _ = _import_tau_bench()
    for env_cls, expected_tasks in ((AirlineEnv, 50), (RetailEnv, 115)):
        env = env_cls(
            user_strategy="human",
            user_model="vllm",
            user_provider="local",
            task_split="test",
            task_index=0,
        )
        assert len(env.tasks) == expected_tasks
        env.user = _NoopUser()
        env.actions = [Action(name="respond", kwargs={"content": "hi"})]
        res = env.calculate_reward()
        assert 0.0 <= float(res.reward) <= 1.0


def test_export_csv_and_excel(tmp_path: Path) -> None:
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    phase = {
        "rounds": 10,
        "proposed": 70,
        "accepted": 40,
        "tokens": 50,
        "seconds": 2.0,
        "positions": [10, 9, 8, 6, 4, 2, 1],
        "length": 5.0,
        "speed": 25.0,
        "acceptance_rates": [1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.1],
    }
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "run_name": "demo_run",
                "datasets": ["aime25", "tau_airline"],
                "max_tokens": 65536,
                "sampling": {
                    "temperature": 1.0,
                    "top_p": 0.8,
                    "top_k": 100,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                    "repetition_penalty": 1.0,
                    "seed": 42,
                },
                "engine": {
                    "model": "/fake/target",
                    "tensor_parallel_size": 8,
                    "max_model_len": 73728,
                    "speculative_config": {
                        "method": "dflash",
                        "model": "/fake/draft",
                        "num_speculative_tokens": 7,
                    },
                },
            }
        )
    )
    (run_dir / "run_summary.json").write_text(
        json.dumps(
            {
                "run_name": "demo_run",
                "target_label": "Qwen3.8-27B",
                "draft_label": "DMTP",
                "draft_step": 28000,
                "mode": "thinking",
                "num_spec_tokens": 7,
                "tp": 8,
                "weighted_length": 5.0,
                "mean_length": 5.0,
                "tokens_per_second": 25.0,
                "datasets": {
                    "aime25": {
                        "dataset": "aime25",
                        "title": "AIME25",
                        "count": 30,
                        "score": 25,
                        "score_unit": "正确数 /30",
                        "overall": phase,
                        "thinking": phase,
                        "response": phase,
                        "truncated_count": 0,
                        "unclosed_think_count": 0,
                    },
                    "tau_airline": {
                        "dataset": "tau_airline",
                        "title": "τ-bench Airline",
                        "count": 50,
                        "score": 30,
                        "score_unit": "pass^1 /50",
                        "overall": phase,
                        "thinking": phase,
                        "response": phase,
                    },
                },
            }
        )
    )

    csv_path, xlsx_path = export_all(tmp_path)
    assert csv_path == tmp_path / CSV_FILENAME
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["run_name"] == "demo_run"
    assert rows[0]["aime25_length"] == "5.0000"
    assert rows[0]["tau_airline_score"] == "30"

    openpyxl = _import_openpyxl()
    if openpyxl is not None:
        assert xlsx_path == tmp_path / EXCEL_FILENAME
        assert xlsx_path.exists()
        wb = openpyxl.load_workbook(xlsx_path)
        assert wb.sheetnames == [
            "总览对比",
            "分阶段与分步接受率",
            "数据集得分与吞吐",
            "运行配置",
        ]
        assert wb["总览对比"].max_row == 2
        assert wb["分阶段与分步接受率"].max_row == 7
        assert wb["数据集得分与吞吐"].max_row == 3
        assert wb["运行配置"].max_row == 2
