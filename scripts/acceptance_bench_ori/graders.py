# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Answer graders (AIME25, GPQA, GSM8K, LiveCodeBench v6) and MT-Bench judge."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import regex as re

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_BENCH_DIR = PROJECT_ROOT / "scripts/acceptance_bench"
if str(LEGACY_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_BENCH_DIR))

from score_aime25 import extract_answer as extract_aime25_answer  # noqa: E402
from score_gpqa import extract_answer_letter as extract_gpqa_letter  # noqa: E402

JUDGE_PROMPTS_JSONL = Path(
    "/extra_panyu/output_text_pz/spec-suite-p08-k100-hnEIs92e/inputs/judge_prompts.jsonl"
)
DEFAULT_JUDGE_MODEL = "/extra_panyu/hf/model/deepseek-ai/DeepSeek-V4.1-Flash-1017"

_NUMBER = r"(?<![\d.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_BOX = (
    r"\\boxed\s*\{\s*(?:\\?[$£€]\s*)?("
    + _NUMBER
    + r")(?=\s*(?:\}|\\(?:text|mathrm|,|;|%|!|quad|mbox)|[%$£€]|[A-Za-z]))"
)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.I)


def _normalize_decimal(value: str) -> str | None:
    try:
        return format(Decimal(value.replace(",", "")).normalize(), "f")
    except InvalidOperation:
        return None


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract numeric answer from GSM8K response using gold-free rules."""
    if not text.strip():
        return None
    for pattern in (r"(?m)^####\s*\\?[$£€]?\s*(" + _NUMBER + r")", _BOX):
        matches = re.findall(pattern, text)
        if matches:
            return _normalize_decimal(matches[-1])
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    while len(lines) > 1 and re.match(
        r"^[\W_]*(?:check(?:ing)?|verif(?:ication|y)|sanity check)\b",
        lines[-1],
        re.I,
    ):
        lines.pop()
    for line in reversed(lines[-4:]):
        if not re.search(_NUMBER, line):
            continue
        for bold in reversed(re.findall(r"\*\*(.+?)\*\*", line)):
            if re.match(r"(?:step|part)\s+\d", bold, re.I):
                continue
            values = re.findall(_NUMBER, bold)
            if len(values) == 1:
                return _normalize_decimal(values[0])
            if "=" in bold and len(re.findall(_NUMBER, bold.rsplit("=", 1)[1])) == 1:
                return _normalize_decimal(
                    re.findall(_NUMBER, bold.rsplit("=", 1)[1])[0]
                )
        values = re.findall(_NUMBER, line)
        if len(values) == 1:
            return _normalize_decimal(values[0])
        quant = re.search(
            r"(?:answer(?:\s+is)?|(?:therefore|thus|so),?\s+[^.!?]{0,80}?"
            r"(?:is|are|has|needs|earns|spent|spends|buys|bought|gets|saves|costs))"
            r"\s*[:=]?\s*\\?[$£€]?\s*(" + _NUMBER + r")",
            line,
            re.I,
        )
        if quant:
            return _normalize_decimal(quant[1])
        if values:
            return _normalize_decimal(values[-1])
    return None


def extract_python_code(text: str) -> str | None:
    """Extract the last fenced Python code block from model output."""
    matches = _CODE_BLOCK_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def _normalize_stdout(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def _run_lcb_stdin_test(
    code_path: Path, test_input: str, expected_output: str, timeout: float
) -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(code_path)],
            input=test_input,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    if proc.returncode != 0:
        return False
    return _normalize_stdout(proc.stdout) == _normalize_stdout(expected_output)


def _run_lcb_functional_test(
    code_src: str,
    func_name: str,
    test_input: str,
    expected_output: str,
    timeout: float,
) -> bool:
    harness = f"""
import json, sys
from typing import *
{code_src}

raw_in = sys.stdin.read()
lines = [l for l in raw_in.splitlines() if l.strip()]
args = [json.loads(l) for l in lines]
if "Solution" in globals():
    fn = getattr(Solution(), {func_name!r})
else:
    fn = globals()[{func_name!r}]
res = fn(*args)
print(json.dumps(res))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tmp:
        tmp.write(harness)
        tmp.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", tmp.name],
                input=test_input,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
    if proc.returncode != 0:
        return False
    try:
        got = json.loads(proc.stdout.strip())
        exp = json.loads(expected_output.strip())
        return got == exp
    except Exception:
        return proc.stdout.strip() == expected_output.strip()


def grade_lcbv6(
    response: str,
    expected: dict[str, Any],
    *,
    timeout: float = 5.0,
) -> tuple[str | None, bool]:
    """Execute extracted Python solution against LiveCodeBench test cases."""
    code = extract_python_code(response)
    if not code:
        return None, False

    tests: list[dict[str, Any]] = list(expected.get("public_tests", [])) + list(
        expected.get("private_tests", [])
    )
    if not tests:
        return "no_tests", False

    func_name = expected.get("func_name")
    passed = 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tmp:
        tmp.write(code)
        tmp.flush()
        code_path = Path(tmp.name)
        for tc in tests:
            ttype = tc.get("testtype", "stdin")
            if ttype == "functional" and func_name:
                ok = _run_lcb_functional_test(
                    code, func_name, tc["input"], tc["output"], timeout
                )
            else:
                ok = _run_lcb_stdin_test(code_path, tc["input"], tc["output"], timeout)
            if not ok:
                return f"pass {passed}/{len(tests)}", False
            passed += 1
    return f"pass {passed}/{len(tests)}", True


def grade_response(
    dataset: str,
    response: str,
    expected: Any,
    *,
    lcb_timeout: float = 5.0,
) -> tuple[Any, bool | None]:
    """Grade one response according to its dataset."""
    if dataset in ("mtbench", "swebench_replay", "swebench_issue_only"):
        return None, None
    if dataset == "aime25":
        val = extract_aime25_answer(response)
        return val, val is not None and str(val) == str(expected)
    if dataset == "gpqa":
        val = extract_gpqa_letter(response)
        return val, val is not None and str(val) == str(expected)
    if dataset == "gsm8k":
        val = extract_gsm8k_answer(response)
        return val, val is not None and Decimal(val) == Decimal(str(expected))
    if dataset == "lcbv6":
        return grade_lcbv6(response, expected, timeout=lcb_timeout)
    raise ValueError(f"Unsupported dataset grader: {dataset!r}")


def judge_mtbench_records(
    records: list[dict[str, Any]],
    *,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    tensor_parallel_size: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run MT-Bench single-v1 LLM grading via DeepSeek-V4.1-Flash-1017."""
    from vllm import LLM, SamplingParams

    template = next(
        r
        for r in map(json.loads, JUDGE_PROMPTS_JSONL.read_text().splitlines())
        if r["name"] == "single-v1"
    )
    tokenizer_mode = "deepseek_v41" if "DeepSeek-V4.1" in judge_model else "auto"
    llm = LLM(
        model=judge_model,
        tokenizer_mode=tokenizer_mode,
        tensor_parallel_size=tensor_parallel_size,
        language_model_only=True,
        max_model_len=73728,
        max_num_seqs=80,
        seed=seed,
    )
    judgments: list[dict[str, Any]] = []
    for i in range(0, len(records), 40):
        batch = records[i : i + 40]
        dialogs = [
            [
                {"role": "system", "content": template["system_prompt"]},
                {
                    "role": "user",
                    "content": template["prompt_template"].format(
                        question=r["prompt"], answer=r["response"]
                    ),
                },
            ]
            for r in batch
        ]
        scores = llm.chat(
            dialogs,
            SamplingParams(temperature=0.0, max_tokens=1536, seed=seed),
            chat_template_kwargs={"thinking": False},
            use_tqdm=False,
        )
        for rec, diag, out in zip(batch, dialogs, scores, strict=True):
            answer = out.outputs[0].text
            rating = re.findall(r"\[\[\s*(10(?:\.0+)?|[1-9](?:\.\d+)?)\s*\]\]", answer)
            if not rating:
                diag.extend(
                    [
                        {"role": "assistant", "content": answer},
                        {
                            "role": "user",
                            "content": (
                                "Return only the numerical rating of the response "
                                "in the specified [[number]] format."
                            ),
                        },
                    ]
                )
                follow = (
                    llm.chat(
                        [diag],
                        SamplingParams(temperature=0.0, max_tokens=80, seed=seed),
                        chat_template_kwargs={"thinking": False},
                        use_tqdm=False,
                    )[0]
                    .outputs[0]
                    .text
                )
                answer += "\nFormat clarification: " + follow
                rating = re.findall(
                    r"\[\[\s*(10(?:\.0+)?|[1-9](?:\.\d+)?)\s*\]\]", follow
                )
            judgments.append(
                {
                    "index": rec["index"],
                    "judge": judge_model,
                    "template": "single-v1",
                    "grade": float(rating[-1]) if rating else None,
                    "judgment": answer,
                }
            )
    return judgments
