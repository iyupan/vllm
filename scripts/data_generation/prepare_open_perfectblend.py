# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare resumable per-user-turn inputs from a pinned Open PerfectBlend snapshot."""

import gzip
import json
import os
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path("/extra_panyu/hf/data/datasets/mlabonne/open-perfectblend")
LIMIT = int(os.environ.get("OPEN_PERFECTBLEND_MAX_TOKENS", "8192"))
if not 0 < LIMIT <= 262144:
    raise ValueError("OPEN_PERFECTBLEND_MAX_TOKENS must be between 1 and 262144")
ROOT = (
    Path(__file__).resolve().parents[1]
    / "generated_data/mlabonne/open-perfectblend/Qwen3.8-27B"
)
if LIMIT != 131072:
    ROOT = ROOT.with_name(f"{ROOT.name}-max{LIMIT}")
MODEL = Path("/extra_panyu/hf/model/Qwen/Qwen3.8-27B")
REVISION = "af60f3c18201652a83a93f46fcfee1b646ba3df7"
CHUNK = 512
ROLES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dump(obj) + "\n")
    tmp.replace(path)


def emit(rows, index):
    path = ROOT / "_inputs" / f"part-{index:05}.jsonl.gz"
    tmp = path.with_suffix(".tmp")
    with (
        tmp.open("wb") as handle,
        gzip.GzipFile(fileobj=handle, mode="wb", compresslevel=1, mtime=0) as stream,
    ):
        for row in rows:
            stream.write((dump(row) + "\n").encode())
    tmp.replace(path)


def prepare():
    snapshot = json.loads((DATA / "snapshot.json").read_text())
    assert snapshot["revision"] == REVISION
    (ROOT / "_inputs").mkdir(parents=True, exist_ok=True)
    counts = Counter()
    pool, seen = {}, Counter()
    rng = random.Random(42)
    sources = Counter()
    part, pending = 0, []
    for si, item in enumerate(snapshot["files"]):
        table = pq.ParquetFile(DATA / item["name"])
        ri = 0
        for batch in table.iter_batches(
            batch_size=512, columns=["conversations", "source"]
        ):
            for raw in batch.to_pylist():
                turns = 0
                messages = []
                for mi, msg in enumerate(raw["conversations"] or []):
                    role, value = ROLES.get(msg["from"]), msg["value"]
                    expected = (
                        "assistant"
                        if messages and messages[-1]["role"] == "user"
                        else "user"
                    )
                    if (
                        not role
                        or not isinstance(value, str)
                        or not value.strip()
                        or (
                            role != expected and not (role == "system" and not messages)
                        )
                    ):
                        counts["rows_with_invalid_suffix"] += 1
                        break
                    messages.append(dict(role=role, content=value))
                    if role != "user":
                        continue
                    record = dict(
                        prompt_id=f"{REVISION}:train:{si}:{ri}:{mi}",
                        source=raw["source"],
                        messages=messages.copy(),
                    )
                    pending.append(record)
                    sources[raw["source"]] += 1
                    turns += 1
                    counts["prompts"] += 1
                    size = sum(len(m["content"]) for m in messages)
                    kind = (
                        "long" if size >= 8000 else "multi" if turns > 1 else "single"
                    )
                    group = (si, kind)
                    seen[group] += 1
                    samples = pool.setdefault(group, [])
                    if len(samples) < 3:
                        samples.append(record)
                    else:
                        pos = rng.randrange(seen[group])
                        if pos < len(samples):
                            samples[pos] = record
                    if len(pending) == CHUNK:
                        emit(pending, part)
                        pending, part = [], part + 1
                counts["rows"] += 1
                counts["multi_user_rows"] += int(turns > 1)
                counts["rows_without_prompt"] += int(not turns)
                ri += 1
        assert ri == table.metadata.num_rows
        print(item["name"], dict(counts), flush=True)
    if pending:
        emit(pending, part)
        part += 1
    assert counts["rows"] == 1420909
    pilot = [row for group in sorted(pool) for row in pool[group]]
    write_json(ROOT / "_inputs/pilot.json", pilot)
    write_json(
        ROOT / "inventory.json",
        dict(
            revision=REVISION,
            parts=part,
            counts=counts,
            sources=sources,
            pilot_count=len(pilot),
            candidate_generations=2 * counts["prompts"],
            files=snapshot["files"],
        ),
    )
    print("Inventory finished", dict(counts), part, len(pilot), flush=True)


if __name__ == "__main__":
    prepare()
