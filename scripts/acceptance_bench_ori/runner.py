# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified native single-pass acceptance benchmark runner.

Runs AIME25, GPQA Diamond, GSM8K, MT-Bench, LiveCodeBench v6, SWE-bench Replay,
and τ-bench (Airline & Retail) using single-pass vLLM generation with
``per_request_spec_decode_metrics="detailed"`` so overall, thinking, response,
and per-sample acceptance metrics are collected in one pass without splitting
thinking and response into two engine calls.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_BENCH_DIR = PROJECT_ROOT / "scripts/acceptance_bench"
if str(LEGACY_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(LEGACY_BENCH_DIR))

from test_mtp_normal_bench import collect_spec_decode_metrics  # noqa: E402

from .datasets import (  # noqa: E402
    DATASET_TITLES,
    TAU_DATASETS,
    TaskItem,
    load_dataset_items,
    resolve_datasets,
)
from .graders import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    grade_response,
    judge_mtbench_records,
)
from .metrics import (  # noqa: E402
    PhaseStats,
    assert_engine_conservation,
    split_request_spec_metrics,
)
from .tau_runner import run_tau_domain  # noqa: E402

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "scripts/output/acceptance_bench_ori"


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _encode_messages(
    tokenizer: Any, messages: list[dict[str, str]], *, thinking: bool
) -> list[int]:
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
        thinking=thinking,
    )
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


def _run_static_dataset(
    llm: Any,
    tokenizer: Any,
    *,
    dataset: str,
    items: list[TaskItem],
    out_dir: Path,
    num_spec_tokens: int,
    sampling_kwargs: dict[str, Any],
    context_limit: int,
    max_tokens: int,
    batch_size: int,
    thinking: bool,
    marker_ids: list[int] | None,
    lcb_timeout: float,
) -> dict[str, Any]:
    from vllm import SamplingParams

    ds_dir = out_dir / dataset
    ds_dir.mkdir(parents=True, exist_ok=True)

    batch_files: list[Path] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        batch_path = ds_dir / f"{start:04d}.json"
        batch_files.append(batch_path)
        if batch_path.exists():
            continue

        prompts_ids = [
            _encode_messages(tokenizer, item.messages, thinking=thinking)
            for item in batch
        ]
        # Truncate overly long replay prefixes from the left if needed to leave
        # generation budget, keeping valid prompt lengths.
        prompt_inputs = []
        params_list = []
        for ids in prompts_ids:
            avail = context_limit - len(ids) - 1
            if avail < 64:
                ids = ids[-(context_limit - 1024) :]
                avail = context_limit - len(ids) - 1
            limit = min(max_tokens, avail)
            prompt_inputs.append({"prompt_token_ids": ids})
            params_list.append(
                SamplingParams(
                    **sampling_kwargs,
                    max_tokens=limit,
                    skip_special_tokens=False,
                )
            )

        eng_pre = (
            collect_spec_decode_metrics(llm, num_spec_tokens)
            if num_spec_tokens > 0
            else None
        )
        t0 = time.perf_counter()
        outputs = llm.generate(prompt_inputs, params_list, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        eng_post = (
            collect_spec_decode_metrics(llm, num_spec_tokens)
            if num_spec_tokens > 0
            else None
        )

        ov_parts: list[PhaseStats] = []
        th_parts: list[PhaseStats] = []
        re_parts: list[PhaseStats] = []
        records: list[dict[str, Any]] = []

        for item, out in zip(batch, outputs, strict=True):
            comp = out.outputs[0]
            tids = list(comp.token_ids)
            spec_m = comp.spec_decode_metrics
            if num_spec_tokens > 0:
                assert spec_m is not None, (
                    f"Missing per-request spec_decode_metrics on {item.task_id}"
                )
                split_idx, ov, th, re_s = split_request_spec_metrics(
                    tids,
                    marker_ids,
                    spec_m.per_step_accepted,
                    spec_m.per_step_drafted,
                    num_spec_tokens,
                    thinking_enabled=thinking,
                )
            else:
                split_idx = None
                ov = PhaseStats(tokens=len(tids), positions=[])
                th = PhaseStats(tokens=0, positions=[])
                re_s = PhaseStats(tokens=len(tids), positions=[])

            ov_parts.append(ov)
            th_parts.append(th)
            re_parts.append(re_s)

            if thinking and split_idx is not None:
                m_len = len(marker_ids) if marker_ids else 0
                think_text = tokenizer.decode(
                    tids[: max(0, split_idx - m_len)], skip_special_tokens=True
                ).strip()
                resp_text = tokenizer.decode(
                    tids[split_idx:], skip_special_tokens=True
                ).strip()
                has_closed_think = True
            elif thinking:
                think_text = tokenizer.decode(tids, skip_special_tokens=True).strip()
                resp_text = ""
                has_closed_think = False
            else:
                think_text = ""
                resp_text = tokenizer.decode(tids, skip_special_tokens=True).strip()
                has_closed_think = True

            predicted, ok = grade_response(
                dataset, resp_text, item.expected, lcb_timeout=lcb_timeout
            )
            prompt_text = (
                item.messages[-1]["content"]
                if len(item.messages) == 1
                else f"[{len(item.messages)} msgs] "
                + (item.messages[-1]["content"][:200])
            )
            records.append(
                {
                    "index": item.index,
                    "task_id": item.task_id,
                    "prompt": prompt_text,
                    "expected": None if dataset == "lcbv6" else item.expected,
                    "predicted": predicted,
                    "correct": ok,
                    "thinking": think_text,
                    "response": resp_text,
                    "thinking_tokens": th.tokens,
                    "response_tokens": re_s.tokens,
                    "total_tokens": ov.tokens,
                    "finish_reason": comp.finish_reason,
                    "closed_think": has_closed_think,
                    "overall": ov.to_dict(),
                    "thinking_stats": th.to_dict(),
                    "response_stats": re_s.to_dict(),
                }
            )

        batch_ov = PhaseStats.combine(ov_parts)
        batch_ov.seconds = elapsed
        batch_th = PhaseStats.combine(th_parts)
        batch_re = PhaseStats.combine(re_parts)
        if num_spec_tokens > 0 and eng_pre is not None and eng_post is not None:
            batch_ov.check()
            assert_engine_conservation(batch_ov, eng_pre, eng_post)

        _save_json(
            batch_path,
            {
                "dataset": dataset,
                "offset": start,
                "count": len(records),
                "overall": batch_ov.to_dict(),
                "thinking": batch_th.to_dict(),
                "response": batch_re.to_dict(),
                "records": records,
            },
        )
        print(
            f"[{dataset}] {start + len(records)}/{len(items)} "
            f"overall={batch_ov.length:.4f} think={batch_th.length:.4f} "
            f"resp={batch_re.length:.4f} ({batch_ov.speed:.1f} tok/s)",
            flush=True,
        )

    # Aggregate dataset summary across batches.
    all_records: list[dict[str, Any]] = []
    ov_all: list[PhaseStats] = []
    th_all: list[PhaseStats] = []
    re_all: list[PhaseStats] = []
    for bp in batch_files:
        data = _read_json(bp)
        all_records.extend(data["records"])
        ov_all.append(PhaseStats.from_dict(data["overall"]))
        th_all.append(PhaseStats.from_dict(data["thinking"]))
        re_all.append(PhaseStats.from_dict(data["response"]))

    ov_tot = PhaseStats.combine(ov_all)
    th_tot = PhaseStats.combine(th_all)
    re_tot = PhaseStats.combine(re_all)
    if num_spec_tokens > 0:
        ov_tot.check()

    score: float | int | None = None
    score_unit = "N/A"
    if dataset in ("aime25", "gpqa", "gsm8k", "lcbv6"):
        score = sum(bool(r["correct"]) for r in all_records)
        score_unit = (
            f"pass@1 /{len(all_records)}"
            if dataset == "lcbv6"
            else f"正确数 /{len(all_records)}"
        )

    summary = {
        "dataset": dataset,
        "title": DATASET_TITLES[dataset],
        "count": len(all_records),
        "score": score,
        "score_unit": score_unit,
        "overall": ov_tot.to_dict(),
        "thinking": th_tot.to_dict(),
        "response": re_tot.to_dict(),
        "truncated_count": sum(r["finish_reason"] == "length" for r in all_records),
        "unclosed_think_count": sum(not r["closed_think"] for r in all_records),
    }
    _save_json(ds_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Native single-pass speculative decoding benchmark suite."
    )
    p.add_argument("--run-name", required=True, help="Unique output directory name.")
    p.add_argument("--target-model", required=True, help="Target model path or ID.")
    p.add_argument("--target-label", default=None, help="Short target name for tables.")
    p.add_argument(
        "--draft-model", default=None, help="Draft checkpoint path (if any)."
    )
    p.add_argument("--draft-label", default="无投机", help="Draft label for tables.")
    p.add_argument("--draft-step", type=int, default=None, help="Optional step number.")
    p.add_argument(
        "--spec-method",
        default="none",
        choices=("none", "dflash", "dspark", "mtp"),
        help="Speculative decoding method.",
    )
    p.add_argument("--num-spec-tokens", type=int, default=7)
    p.add_argument("--draft-sample-method", default="probabilistic")
    p.add_argument("--rejection-sample-method", default="block")
    p.add_argument("--tp", type=int, default=8, help="Tensor parallel size.")
    p.add_argument("--max-model-len", type=int, default=73728)
    p.add_argument("--max-num-seqs", type=int, default=192)
    p.add_argument("--gpu-memory-utilization", type=float, default=None)
    p.add_argument("--tokenizer-mode", default=None)
    p.add_argument(
        "--mode",
        default="thinking",
        choices=("thinking", "non_thinking"),
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help="Suite aliases (core4, coding_tools, all) or dataset names.",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--swe-replay-samples", type=int, default=200)
    p.add_argument("--lcb-include-private", action="store_true")
    p.add_argument("--lcb-timeout", type=float, default=5.0)
    p.add_argument("--tau-max-turns", type=int, default=30)
    p.add_argument("--tau-batch-size", type=int, default=64)
    p.add_argument("--tau-max-tokens-per-turn", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=192)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-mtbench-judge", action="store_true")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--skip-export", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    datasets = resolve_datasets(args.datasets)
    thinking = args.mode == "thinking"
    num_spec = 0 if args.spec_method == "none" else args.num_spec_tokens
    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    target_label = args.target_label or Path(args.target_model).name
    sampling_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
    }
    engine_kwargs: dict[str, Any] = {
        "model": args.target_model,
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "language_model_only": True,
        "disable_log_stats": False,
        "trust_remote_code": True,
        "seed": args.seed,
    }
    if args.gpu_memory_utilization is not None:
        engine_kwargs["gpu_memory_utilization"] = args.gpu_memory_utilization
    if args.tokenizer_mode is not None:
        engine_kwargs["tokenizer_mode"] = args.tokenizer_mode
    elif "DeepSeek-V4.1" in args.target_model:
        engine_kwargs["tokenizer_mode"] = "deepseek_v41"

    if num_spec > 0:
        spec_cfg: dict[str, Any] = {
            "method": args.spec_method,
            "num_speculative_tokens": num_spec,
            "draft_sample_method": args.draft_sample_method,
            "rejection_sample_method": args.rejection_sample_method,
            "enable_adaptive_verification": False,
        }
        if args.draft_model:
            spec_cfg["model"] = args.draft_model
        engine_kwargs["speculative_config"] = spec_cfg
        engine_kwargs["per_request_spec_decode_metrics"] = "detailed"

    run_config = {
        "run_name": args.run_name,
        "target_label": target_label,
        "draft_label": args.draft_label,
        "draft_step": args.draft_step,
        "mode": args.mode,
        "datasets": datasets,
        "max_tokens": args.max_tokens,
        "sampling": sampling_kwargs,
        "engine": engine_kwargs,
    }
    _save_json(run_dir / "config.json", run_config)

    # Only initialize the LLM if at least one requested dataset is unfinished.
    pending = [ds for ds in datasets if not (run_dir / ds / "summary.json").exists()]
    if pending:
        from vllm import LLM

        llm = LLM(**engine_kwargs)
        tokenizer = llm.get_tokenizer()
        marker_ids = (
            tokenizer.encode("</think>", add_special_tokens=False) if thinking else None
        )

        for ds in pending:
            if ds in TAU_DATASETS:
                domain = ds.removeprefix("tau_")
                res = run_tau_domain(
                    llm,
                    tokenizer,
                    domain=domain,
                    num_spec_tokens=num_spec,
                    sampling_kwargs=sampling_kwargs,
                    context_limit=args.max_model_len,
                    max_tokens_per_turn=args.tau_max_tokens_per_turn,
                    thinking=thinking,
                    marker_ids=marker_ids,
                    max_samples=args.max_samples,
                    max_turns=args.tau_max_turns,
                    batch_size=args.tau_batch_size,
                )
                ds_dir = run_dir / ds
                ds_dir.mkdir(parents=True, exist_ok=True)
                _save_json(ds_dir / "records.json", res["records"])
                summary = {
                    "dataset": ds,
                    "title": DATASET_TITLES[ds],
                    "count": res["count"],
                    "score": res["score"],
                    "score_unit": res["score_unit"],
                    "overall": res["overall"],
                    "thinking": res["thinking"],
                    "response": res["response"],
                }
                _save_json(ds_dir / "summary.json", summary)
            else:
                items = load_dataset_items(
                    ds,
                    max_samples=args.max_samples,
                    swe_replay_samples=args.swe_replay_samples,
                    lcb_include_private=args.lcb_include_private,
                    seed=args.seed,
                )
                _run_static_dataset(
                    llm,
                    tokenizer,
                    dataset=ds,
                    items=items,
                    out_dir=run_dir,
                    num_spec_tokens=num_spec,
                    sampling_kwargs=sampling_kwargs,
                    context_limit=args.max_model_len,
                    max_tokens=args.max_tokens,
                    batch_size=args.batch_size,
                    thinking=thinking,
                    marker_ids=marker_ids,
                    lcb_timeout=args.lcb_timeout,
                )
        del tokenizer
        del llm
        gc.collect()

    # Optional MT-Bench LLM judge (runs after freeing main engine GPUs).
    if "mtbench" in datasets and not args.skip_mtbench_judge:
        mt_dir = run_dir / "mtbench"
        judge_path = mt_dir / "judgments.json"
        if not judge_path.exists():
            mt_records = [
                r
                for bp in sorted(mt_dir.glob("[0-9][0-9][0-9][0-9].json"))
                for r in _read_json(bp)["records"]
            ]
            judgments = judge_mtbench_records(
                mt_records,
                judge_model=args.judge_model,
                tensor_parallel_size=args.tp,
                seed=args.seed,
            )
            _save_json(judge_path, judgments)
        judgments = _read_json(judge_path)
        valid = [j["grade"] for j in judgments if j["grade"] is not None]
        mt_summary = _read_json(mt_dir / "summary.json")
        mt_summary["score"] = sum(valid) / len(valid) if valid else None
        mt_summary["score_unit"] = "均分 /10"
        mt_summary["valid_judgments"] = len(valid)
        _save_json(mt_dir / "summary.json", mt_summary)

    # Assemble run-level summary.json.
    ds_summaries = {
        ds: _read_json(run_dir / ds / "summary.json")
        for ds in datasets
        if (run_dir / ds / "summary.json").exists()
    }
    all_ov = [PhaseStats.from_dict(s["overall"]) for s in ds_summaries.values()]
    combined_ov = PhaseStats.combine(all_ov)
    mean_len = (
        sum(s["overall"]["length"] for s in ds_summaries.values()) / len(ds_summaries)
        if ds_summaries
        else 0.0
    )
    run_summary = {
        "run_name": args.run_name,
        "target_label": target_label,
        "draft_label": args.draft_label,
        "draft_step": args.draft_step,
        "mode": args.mode,
        "num_spec_tokens": num_spec,
        "tp": args.tp,
        "weighted_length": combined_ov.length,
        "mean_length": mean_len,
        "tokens_per_second": combined_ov.speed,
        "datasets": ds_summaries,
    }
    _save_json(run_dir / "run_summary.json", run_summary)
    print(
        f"\nDONE {args.run_name}: weighted={combined_ov.length:.4f}, "
        f"mean={mean_len:.4f}, speed={combined_ov.speed:.1f} tok/s",
        flush=True,
    )

    if not args.skip_export:
        from .export import export_all

        export_all(args.output_root)


if __name__ == "__main__":
    main()
