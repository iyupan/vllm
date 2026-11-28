# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Open PerfectBlend generation against three recorded MTP-on shards."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path


def compare(bench):
    import open_perfectblend_replay as worker

    from vllm import LLM, SamplingParams

    original = bench.parent
    bench.mkdir(parents=True, exist_ok=True)
    config = json.loads((original / "run_config.json").read_text())
    settings = dict(config["engine"])
    settings.pop("speculative_config")
    worker.write_json(bench / "engine_off.json", settings)
    for mode in config["modes"]:
        (bench / mode).mkdir(exist_ok=True)
    llm = LLM(**settings)
    tok = llm.get_tokenizer()
    assert llm.llm_engine.vllm_config.speculative_config is None
    llm.generate(
        ["Warm up the inference engine."],
        SamplingParams(max_tokens=16, temperature=0),
        use_tqdm=False,
    )
    for i in range(3):
        name = f"part-{i:05}"
        ref = json.loads((original / "_done" / f"{name}.json").read_text())
        with (original / "thinking" / f"{name}.jsonl").open() as f:
            base = [json.loads(line) for line in f]
        with gzip.open(original / "_inputs" / f"{name}.jsonl.gz", "rt") as f:
            rows_by_id = {v["prompt_id"]: v for line in f if (v := json.loads(line))}
        rows = [rows_by_id[b["prompt_id"]] for b in base]
        assert len(rows) == ref["inputs"] == 512
        assert all(
            r["messages"] == b["prompt"] for r, b in zip(rows, base, strict=True)
        )
        start = time.monotonic()
        allowed, excluded = worker.screen(llm, tok, rows, config)
        assert not excluded and len(allowed) == len(rows)
        differences = sum(
            bool(r.get("reviewed")) != b["reviewed"]
            for r, b in zip(rows, base, strict=True)
        )
        for r, b in zip(rows, base, strict=True):
            r["reviewed"] = b["reviewed"]
            assert all(
                len(
                    worker.template(
                        tok, worker.generation_messages(r, config), v, config
                    )
                )
                < settings["max_model_len"]
                for v in [True, False]
            )
        metrics = {}
        complete = {}
        for mode in config["modes"]:
            complete[mode], metrics[mode] = worker.generate_mode(
                llm, tok, rows, mode, name, config=config, output_dir=bench
            )
        elapsed = time.monotonic() - start
        for mode in config["modes"]:
            with (
                (original / mode / f"{name}.jsonl").open() as f1,
                (bench / mode / f"{name}.jsonl").open() as f2,
            ):
                for l1, l2 in zip(f1, f2, strict=True):
                    x, y = json.loads(l1), json.loads(l2)
                    assert all(
                        x[k] == y[k]
                        for k in (
                            "prompt_id",
                            "prompt",
                            "mode",
                            "reviewed",
                            "prompt_tokens",
                            "max_tokens",
                        )
                    )
        report = dict(
            part=name,
            on=ref,
            off=dict(
                inputs=len(rows),
                paired=len(complete["thinking"] & complete["non_thinking"]),
                modes=metrics,
                seconds=elapsed,
            ),
            screen_differences=differences,
        )
        worker.write_json(bench / f"{name}.comparison.json", report)
        print(name, "MTP on/off seconds:", ref["seconds"], elapsed, flush=True)


def report(root):
    comparisons = [
        json.loads((root / f"part-{i:05d}.comparison.json").read_text())
        for i in range(3)
    ]
    rows = []
    for group in [[s] for s in comparisons] + [comparisons]:
        part = group[0]["part"] if len(group) == 1 else "total"
        for mode in ["thinking", "non_thinking", "both"]:
            row = dict(part=part, mode=mode)
            for key in ["on", "off"]:
                seconds = output_tokens = count = complete = 0
                for s in group:
                    t = s[key]
                    measurements = t["modes"]
                    if mode == "both":
                        seconds += t["seconds"]
                        output_tokens += sum(
                            v["output_tokens"] for v in measurements.values()
                        )
                        count += t["inputs"]
                        complete += t["paired"]
                    else:
                        m = measurements[mode]
                        seconds += m["seconds"]
                        output_tokens += m["output_tokens"]
                        count += m["records"]
                        complete += m["trainable"]
                row.update(
                    {
                        f"{key}_seconds": seconds,
                        f"{key}_output_tokens": output_tokens,
                        f"{key}_tokens_per_second": output_tokens / seconds,
                        f"{key}_completed": complete,
                        f"{key}_count": count,
                        f"{key}_completed_per_hour": complete * 3600 / seconds,
                    }
                )
            row["on_over_off_tokens_per_second"] = (
                row["on_tokens_per_second"] / row["off_tokens_per_second"]
            )
            row["on_over_off_completed_per_hour"] = (
                row["on_completed_per_hour"] / row["off_completed_per_hour"]
            )
            rows.append(row)
    with (root / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(
            r["part"],
            r["mode"],
            *(
                round(r[k], 2)
                for k in (
                    "on_seconds",
                    "off_seconds",
                    "on_tokens_per_second",
                    "off_tokens_per_second",
                    "on_over_off_completed_per_hour",
                )
            ),
            r["on_completed"],
            r["off_completed"],
            r["on_output_tokens"],
            r["off_output_tokens"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compare", "report"])
    parser.add_argument(
        "directory", type=Path, help="Comparison directory inside the generation run"
    )
    args = parser.parse_args()
    if args.action == "compare":
        compare(args.directory.resolve())
    report(args.directory.resolve())


if __name__ == "__main__":
    main()
