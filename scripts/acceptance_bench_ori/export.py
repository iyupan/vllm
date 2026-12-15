# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export aggregated CSV and standalone Excel workbook for acceptance_bench_ori."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from .datasets import DATASET_TITLES, SUITES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "scripts/output/acceptance_bench_ori"
EXCEL_FILENAME = "acceptance_bench_ori_汇总.xlsx"
CSV_FILENAME = "results.csv"
FALLBACK_OPENPYXL_DIR = Path("/tmp/spec-xlsx-tdCVSxV3/packages")

DEFAULT_DATASET_ORDER: tuple[str, ...] = SUITES["all"]


def _import_openpyxl() -> Any | None:
    """Import openpyxl, falling back to local package directory if present."""
    try:
        import openpyxl

        return openpyxl
    except ImportError:
        if FALLBACK_OPENPYXL_DIR.is_dir():
            path_str = str(FALLBACK_OPENPYXL_DIR)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            try:
                import openpyxl

                return openpyxl
            except ImportError:
                return None
        return None


def _load_runs(output_root: Path) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Load all (run_summary, config) pairs under output_root sorted by run_name."""
    if not output_root.exists():
        return []
    runs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for summary_path in sorted(output_root.glob("*/run_summary.json")):
        run_dir = summary_path.parent
        summary = json.loads(summary_path.read_text())
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        runs.append((summary, cfg))
    runs.sort(key=lambda pair: str(pair[0].get("run_name", "")))
    return runs


def _ordered_datasets(
    runs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> list[str]:
    present: set[str] = set()
    for summary, _ in runs:
        present.update(summary.get("datasets", {}).keys())
    ordered = list(DEFAULT_DATASET_ORDER)
    for ds in sorted(present):
        if ds not in ordered:
            ordered.append(ds)
    return ordered


def _fmt_float(val: Any, digits: int = 4) -> str:
    if val is None:
        return ""
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def _fmt_score(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(int(val))
    if isinstance(val, int):
        return str(val)
    try:
        return f"{float(val):.2f}"
    except (TypeError, ValueError):
        return str(val)


def _write_csv(
    output_root: Path,
    runs: list[tuple[dict[str, Any], dict[str, Any]]],
    datasets: list[str],
) -> Path:
    csv_path = output_root / CSV_FILENAME
    fieldnames = [
        "run_name",
        "target_label",
        "draft_label",
        "draft_step",
        "mode",
        "spec_method",
        "num_spec_tokens",
        "tp",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "datasets_count",
        "weighted_length",
        "mean_length",
        "tokens_per_second",
    ]
    for ds in datasets:
        fieldnames.extend(
            [
                f"{ds}_length",
                f"{ds}_think_length",
                f"{ds}_resp_length",
                f"{ds}_score",
                f"{ds}_count",
                f"{ds}_speed",
            ]
        )

    tmp_path = csv_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for summary, cfg in runs:
            engine = cfg.get("engine", {})
            spec_cfg = engine.get("speculative_config", {})
            sampling = cfg.get("sampling", {})
            ds_map = summary.get("datasets", {})
            row: dict[str, Any] = {
                "run_name": summary.get("run_name", ""),
                "target_label": summary.get("target_label", ""),
                "draft_label": summary.get("draft_label", ""),
                "draft_step": (
                    ""
                    if summary.get("draft_step") is None
                    else summary.get("draft_step")
                ),
                "mode": summary.get("mode", ""),
                "spec_method": spec_cfg.get("method", "none"),
                "num_spec_tokens": summary.get("num_spec_tokens", 0),
                "tp": summary.get("tp", engine.get("tensor_parallel_size", "")),
                "max_tokens": cfg.get("max_tokens", ""),
                "temperature": sampling.get("temperature", ""),
                "top_p": sampling.get("top_p", ""),
                "top_k": sampling.get("top_k", ""),
                "presence_penalty": sampling.get("presence_penalty", ""),
                "datasets_count": len(ds_map),
                "weighted_length": _fmt_float(summary.get("weighted_length")),
                "mean_length": _fmt_float(summary.get("mean_length")),
                "tokens_per_second": _fmt_float(
                    summary.get("tokens_per_second"), digits=1
                ),
            }
            for ds in datasets:
                info = ds_map.get(ds)
                if not info:
                    continue
                ov = info.get("overall", {})
                th = info.get("thinking", {})
                re_s = info.get("response", {})
                row[f"{ds}_length"] = _fmt_float(ov.get("length"))
                row[f"{ds}_think_length"] = _fmt_float(th.get("length"))
                row[f"{ds}_resp_length"] = _fmt_float(re_s.get("length"))
                row[f"{ds}_score"] = _fmt_score(info.get("score"))
                row[f"{ds}_count"] = info.get("count", "")
                row[f"{ds}_speed"] = _fmt_float(ov.get("speed"), digits=1)
            writer.writerow(row)
    tmp_path.replace(csv_path)
    return csv_path


def _style_sheet(ws: Any, openpyxl: Any, col_formats: dict[int, str]) -> None:
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    zebra_fill = PatternFill("solid", fgColor="F5F8FC")
    thin = Side(border_style="thin", color="D9E1F2")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 24

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    for row_idx in range(2, ws.max_row + 1):
        is_even = row_idx % 2 == 0
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if is_even:
                cell.fill = zebra_fill
            cell.border = border
            fmt = col_formats.get(col_idx)
            if fmt and isinstance(cell.value, (int, float)):
                cell.number_format = fmt
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    for col_idx in range(1, ws.max_column + 1):
        max_len = 8
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is None:
                continue
            text = str(val)
            # Count CJK chars roughly as width 2 for clean column sizing.
            width = sum(2 if ord(ch) > 127 else 1 for ch in text)
            if width > max_len:
                max_len = width
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 48)


def _write_excel(
    output_root: Path,
    runs: list[tuple[dict[str, Any], dict[str, Any]]],
    datasets: list[str],
) -> Path | None:
    openpyxl = _import_openpyxl()
    if openpyxl is None:
        print(
            "[export] WARNING: openpyxl not available; skipped Excel generation.",
            file=sys.stderr,
        )
        return None

    wb = openpyxl.Workbook()

    # --- Sheet 1: 总览对比 ---
    ws1 = wb.active
    ws1.title = "总览对比"
    headers1 = [
        "运行名",
        "目标模型",
        "Draft",
        "Step",
        "模式",
        "Spec方法",
        "K",
        "TP",
        *[DATASET_TITLES.get(ds, ds) for ds in datasets],
        "加权接受长度",
        "数据集均长",
        "整体吞吐(tok/s)",
    ]
    ws1.append(headers1)
    for summary, cfg in runs:
        engine = cfg.get("engine", {})
        spec_cfg = engine.get("speculative_config", {})
        ds_map = summary.get("datasets", {})
        ds_vals = [
            float(ds_map[ds]["overall"]["length"]) if ds in ds_map else None
            for ds in datasets
        ]
        ws1.append(
            [
                summary.get("run_name", ""),
                summary.get("target_label", ""),
                summary.get("draft_label", ""),
                summary.get("draft_step"),
                summary.get("mode", ""),
                spec_cfg.get("method", "none"),
                summary.get("num_spec_tokens", 0),
                summary.get("tp", engine.get("tensor_parallel_size")),
                *ds_vals,
                float(summary.get("weighted_length", 0.0)),
                float(summary.get("mean_length", 0.0)),
                float(summary.get("tokens_per_second", 0.0)),
            ]
        )
    fmts1: dict[int, str] = {4: "#,##0", 7: "#,##0", 8: "#,##0"}
    for idx in range(9, 9 + len(datasets) + 2):
        fmts1[idx] = "0.0000"
    fmts1[9 + len(datasets) + 2] = "0.0"
    _style_sheet(ws1, openpyxl, fmts1)

    # --- Sheet 2: 分阶段与分步接受率 ---
    ws2 = wb.create_sheet("分阶段与分步接受率")
    max_k = max(
        (int(summary.get("num_spec_tokens", 0)) for summary, _ in runs),
        default=0,
    )
    max_k = max(max_k, 1)
    headers2 = [
        "运行名",
        "数据集",
        "阶段",
        "Verify轮数",
        "提议Draft",
        "接受Draft",
        "生成Token",
        "平均接受长度",
        "吞吐(tok/s)",
        *[f"Pos {i}" for i in range(1, max_k + 1)],
    ]
    ws2.append(headers2)
    phase_labels = (("overall", "全程"), ("thinking", "思考"), ("response", "回答"))
    for summary, _ in runs:
        run_name = summary.get("run_name", "")
        ds_map = summary.get("datasets", {})
        for ds in datasets:
            if ds not in ds_map:
                continue
            info = ds_map[ds]
            for key, label in phase_labels:
                st = info.get(key)
                if not st:
                    continue
                rates = list(st.get("acceptance_rates", []))
                padded = [
                    float(rates[i]) if i < len(rates) else None for i in range(max_k)
                ]
                ws2.append(
                    [
                        run_name,
                        DATASET_TITLES.get(ds, ds),
                        label,
                        int(st.get("rounds", 0)),
                        int(st.get("proposed", 0)),
                        int(st.get("accepted", 0)),
                        int(st.get("tokens", 0)),
                        float(st.get("length", 0.0)),
                        float(st.get("speed", 0.0)) if key == "overall" else None,
                        *padded,
                    ]
                )
    fmts2: dict[int, str] = {
        4: "#,##0",
        5: "#,##0",
        6: "#,##0",
        7: "#,##0",
        8: "0.0000",
        9: "0.0",
    }
    for idx in range(10, 10 + max_k):
        fmts2[idx] = "0.0%"
    _style_sheet(ws2, openpyxl, fmts2)

    # --- Sheet 3: 数据集得分与吞吐 ---
    ws3 = wb.create_sheet("数据集得分与吞吐")
    headers3 = [
        "运行名",
        "数据集",
        "样本数",
        "得分",
        "得分单位",
        "全程长度",
        "思考长度",
        "回答长度",
        "截断数",
        "未闭合Think数",
        "吞吐(tok/s)",
    ]
    ws3.append(headers3)
    for summary, _ in runs:
        run_name = summary.get("run_name", "")
        ds_map = summary.get("datasets", {})
        for ds in datasets:
            if ds not in ds_map:
                continue
            info = ds_map[ds]
            ws3.append(
                [
                    run_name,
                    DATASET_TITLES.get(ds, ds),
                    int(info.get("count", 0)),
                    info.get("score"),
                    info.get("score_unit", "N/A"),
                    float(info.get("overall", {}).get("length", 0.0)),
                    float(info.get("thinking", {}).get("length", 0.0)),
                    float(info.get("response", {}).get("length", 0.0)),
                    info.get("truncated_count"),
                    info.get("unclosed_think_count"),
                    float(info.get("overall", {}).get("speed", 0.0)),
                ]
            )
    fmts3 = {
        3: "#,##0",
        4: "0.00",
        6: "0.0000",
        7: "0.0000",
        8: "0.0000",
        9: "#,##0",
        10: "#,##0",
        11: "0.0",
    }
    _style_sheet(ws3, openpyxl, fmts3)

    # --- Sheet 4: 运行配置 ---
    ws4 = wb.create_sheet("运行配置")
    headers4 = [
        "运行名",
        "目标模型路径",
        "Draft路径",
        "模式",
        "Spec方法",
        "K",
        "TP",
        "max_model_len",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "seed",
        "数据集列表",
    ]
    ws4.append(headers4)
    for summary, cfg in runs:
        engine = cfg.get("engine", {})
        spec_cfg = engine.get("speculative_config", {})
        sampling = cfg.get("sampling", {})
        ws4.append(
            [
                summary.get("run_name", ""),
                engine.get("model", ""),
                spec_cfg.get("model", ""),
                summary.get("mode", ""),
                spec_cfg.get("method", "none"),
                summary.get("num_spec_tokens", 0),
                summary.get("tp", engine.get("tensor_parallel_size")),
                engine.get("max_model_len"),
                cfg.get("max_tokens"),
                sampling.get("temperature"),
                sampling.get("top_p"),
                sampling.get("top_k"),
                sampling.get("min_p"),
                sampling.get("presence_penalty"),
                sampling.get("repetition_penalty"),
                sampling.get("seed"),
                ", ".join(cfg.get("datasets", list(summary.get("datasets", {})))),
            ]
        )
    fmts4 = {
        6: "#,##0",
        7: "#,##0",
        8: "#,##0",
        9: "#,##0",
        10: "0.00",
        11: "0.00",
        12: "#,##0",
        13: "0.00",
        14: "0.00",
        15: "0.00",
        16: "#,##0",
    }
    _style_sheet(ws4, openpyxl, fmts4)

    xlsx_path = output_root / EXCEL_FILENAME
    tmp_path = xlsx_path.with_suffix(".xlsx.tmp")
    wb.save(tmp_path)
    tmp_path.replace(xlsx_path)
    return xlsx_path


def export_all(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> tuple[Path, Path | None]:
    """Aggregate all completed runs under output_root into CSV and Excel."""
    output_root.mkdir(parents=True, exist_ok=True)
    runs = _load_runs(output_root)
    datasets = _ordered_datasets(runs)
    csv_path = _write_csv(output_root, runs, datasets)
    xlsx_path = _write_excel(output_root, runs, datasets)
    print(f"[export] CSV: {csv_path} ({len(runs)} runs)", flush=True)
    if xlsx_path is not None:
        print(f"[export] Excel: {xlsx_path}", flush=True)
    return csv_path, xlsx_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export acceptance_bench_ori runs to CSV and Excel."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root directory containing per-run subdirectories.",
    )
    args = parser.parse_args(argv)
    export_all(args.output_root)


if __name__ == "__main__":
    main()
