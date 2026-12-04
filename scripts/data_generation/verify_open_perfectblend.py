# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify Open PerfectBlend generation against its input manifest."""

import argparse
import gzip
import json
import math
import os
import time
from collections import Counter

from prepare_open_perfectblend import (
    AUDIT_DIR,
    INDEX_DIR,
    LIMIT,
    MODES,
    REVISION,
    ROOT,
    VALID_STATUS,
    dump,
    write_json,
)


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check(name, original, hist):
    summary = json.loads((ROOT / "_done" / f"{name}.json").read_text())
    audit = records(ROOT / AUDIT_DIR / f"{name}.jsonl")
    assert len(original) == len(audit) == summary["inputs"]
    refs = {r["prompt_id"]: r for r in original}
    assert len(refs) == len(original)
    assert [r["prompt_id"] for r in audit] == list(refs)
    ids = None
    for mode in MODES:
        data = records(ROOT / mode / f"{name}.jsonl")
        mode_ids = [r["prompt_id"] for r in data]
        assert len(data) == len(set(mode_ids)) == summary["modes"][mode]["records"]
        assert (
            sum(r["output_tokens"] for r in data)
            == summary["modes"][mode]["output_tokens"]
        )
        if ids is not None:
            assert mode_ids == ids
        ids = mode_ids
        trained = set()
        for r in data:
            key = r["prompt_id"]
            hist[mode][r["output_tokens"]] += 1
            assert r["mode"] == mode and r["prompt"] == refs[key]["messages"]
            assert (
                r["source"] == refs[key]["source"] and r["prompt"][-1]["role"] == "user"
            )
            assert (
                0
                <= r["output_tokens"]
                <= r["max_tokens"]
                == min(LIMIT, 262144 - r["prompt_tokens"])
            )
            assert len(r["completion"]) == 1
            output = r["completion"][0]
            assert output["role"] == "assistant"
            assert ("reasoning_content" in output) == (mode == "thinking")
            valid = r["finish_reason"] == "stop" and bool(output["content"].strip())
            if mode == "thinking":
                valid = valid and bool(output["reasoning_content"].strip())
            assert r["trainable"] == valid
            if valid:
                trained.add(key)
        assert trained == {r["prompt_id"] for r in audit if r[mode + "_trainable"]}
    clean = set()
    for r in audit:
        valid = all(r[f"{mode}_trainable"] for mode in MODES)
        assert valid == (r["status"] == VALID_STATUS)
        if valid:
            clean.add(r["prompt_id"])
    assert len(clean) == summary[VALID_STATUS]
    assert set(ids) == {
        r["prompt_id"] for r in audit if r["status"] in (VALID_STATUS, "incomplete")
    }
    index = ROOT / INDEX_DIR / f"{name}.jsonl"
    tmp = index.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        for offset, key in enumerate(ids):
            if key in clean:
                stream.write(dump(dict(prompt_id=key, part=name, row=offset)) + "\n")
    tmp.replace(index)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", help="Verify just one completed part")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Verify each part as soon as it is committed",
    )
    args = parser.parse_args()
    inventory = json.loads((ROOT / "inventory.json").read_text())
    assert inventory["revision"] == REVISION
    (ROOT / INDEX_DIR).mkdir(exist_ok=True)
    pilot = json.loads((ROOT / "_inputs/pilot.json").read_text())
    pilot_ids = {r["prompt_id"] for r in pilot}
    names = ["part-pilot"] + [f"part-{i:05}" for i in range(inventory["parts"])]
    if args.part:
        if args.part not in names:
            parser.error("Unknown part")
        names = [args.part]
    elif not args.watch:
        assert (ROOT / "generation_finished.json").is_file()
    totals = Counter()
    metrics = {mode: Counter() for mode in MODES}
    hist = {mode: Counter() for mode in MODES}
    last = (-1, -1, -1)
    seconds = output_bytes = reused_inputs = 0
    for name in names:
        if args.watch:
            while not (ROOT / "_done" / f"{name}.json").is_file():
                time.sleep(15)
        if name == "part-pilot":
            items = pilot
        else:
            with gzip.open(ROOT / "_inputs" / f"{name}.jsonl.gz", "rt") as stream:
                items = []
                for line in stream:
                    row = json.loads(line)
                    rev, split, *coords = row["prompt_id"].split(":")
                    coords = tuple(map(int, coords))
                    assert rev == REVISION and split == "train" and coords > last
                    last = coords
                    if row["prompt_id"] not in pilot_ids:
                        items.append(row)
        stats = check(name, items, hist)
        seconds += stats["seconds"]
        reused_inputs += stats.get("reused_inputs", 0)
        output_bytes += sum(m["bytes"] for m in stats["modes"].values())
        totals.update({"inputs": len(items), VALID_STATUS: stats[VALID_STATUS]})
        totals.update(stats["excluded"])
        for mode in MODES:
            m = stats["modes"][mode]
            metrics[mode]["reused_output_tokens"] += m.get("reused_output_tokens", 0)
            metrics[mode]["at_output_limit"] += m.get(
                "at_output_limit", m.get("at_128k", 0)
            )
            metrics[mode].update(
                {
                    k: m[k]
                    for k in (
                        "records",
                        "output_tokens",
                        "seconds",
                        "over_32k",
                        "empty",
                        "bytes",
                    )
                }
            )
        if args.watch:
            expected = inventory["counts"]["prompts"]
            generated = totals["inputs"] - reused_inputs
            write_json(
                ROOT / "verified_progress.json",
                dict(
                    last_completed=name,
                    checked=totals,
                    expected=expected,
                    projected_output_bytes=round(
                        output_bytes * expected / totals["inputs"]
                    ),
                    estimated_remaining_days=(
                        seconds * (expected - totals["inputs"]) / generated / 86400
                        if generated
                        else None
                    ),
                    updated_unix=time.time(),
                ),
            )
    if not args.part:
        assert totals["inputs"] == inventory["counts"]["prompts"]
        assert len({m["records"] for m in metrics.values()}) == 1
        for mode in MODES:
            m = metrics[mode]
            ordered = sorted(hist[mode].items())
            for label, q in [("p95", 0.95), ("p99", 0.99)]:
                seen = 0
                for length, count in ordered:
                    seen += count
                    if seen >= math.ceil(q * m["records"]):
                        m[label] = length
                        break
            m["over_32k_fraction"] = m["over_32k"] / m["records"]
            m["tokens_per_second"] = (
                (m["output_tokens"] - m["reused_output_tokens"]) / m["seconds"]
                if m["seconds"]
                else None
            )
        write_json(
            ROOT / ("live_verified.json" if args.watch else "verified.json"),
            dict(totals=totals, modes=metrics),
        )
    print(dump(totals), flush=True)


if __name__ == "__main__":
    main()
