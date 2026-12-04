# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Partition prepared prompts into four reproducible, disjoint groups."""

import gzip
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

from prepare_open_perfectblend import (
    CHUNK,
    GROUP,
    MODES,
    REVISION,
    ROOT,
    SPLIT_ROOT,
    write_json,
)


def split():
    if GROUP is not None:
        raise ValueError(
            "Run without OPEN_PERFECTBLEND_GROUP to prepare all four groups"
        )
    if SPLIT_ROOT.exists():
        raise FileExistsError(SPLIT_ROOT)

    inventory = json.loads((ROOT / "inventory.json").read_text())
    assert inventory["revision"] == REVISION
    total = inventory["counts"]["prompts"]
    # Shuffle balanced labels, retaining the source order within each group.
    labels = bytearray(range(4)) * (total // 4) + bytearray(range(total % 4))
    random.Random(42).shuffle(labels)
    pilot_ids = {
        r["prompt_id"] for r in json.loads((ROOT / "_inputs/pilot.json").read_text())
    }
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".split-") as tmp:
        stage = Path(tmp) / "groups"
        dirs = [stage / f"group-{n:02d}" for n in range(1, 5)]
        buffers = [[] for _ in dirs]
        sources = [Counter() for _ in dirs]
        pilots = [[] for _ in dirs]
        hashes = [hashlib.sha256() for _ in dirs]
        parts = [0] * 4
        for d in dirs:
            (d / "_inputs").mkdir(parents=True)

        def flush(group):
            path = dirs[group] / "_inputs" / f"part-{parts[group]:05d}.jsonl.gz"
            with gzip.open(path, "wb", compresslevel=1) as stream:
                stream.writelines(buffers[group])
            buffers[group].clear()
            parts[group] += 1

        offset = 0
        previous = (-1, -1, -1)
        for i in range(inventory["parts"]):
            with gzip.open(ROOT / "_inputs" / f"part-{i:05d}.jsonl.gz", "rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["prompt_id"]
                    rev, subset, *coords = key.split(":")
                    current = tuple(map(int, coords))
                    assert rev == REVISION and subset == "train" and current > previous
                    previous = current
                    group = labels[offset]
                    offset += 1
                    buffers[group].append(line)
                    sources[group][row["source"]] += 1
                    hashes[group].update((key + "\n").encode())
                    if key in pilot_ids:
                        pilots[group].append(row)
                    if len(buffers[group]) == CHUNK:
                        flush(group)

        assert offset == total
        assert sum(map(len, pilots)) == len(pilot_ids)
        counts = [sum(c.values()) for c in sources]
        assert max(counts) - min(counts) <= 1
        for g, d in enumerate(dirs):
            if buffers[g]:
                flush(g)
            assert pilots[g]
            write_json(d / "_inputs/pilot.json", pilots[g])
            write_json(
                d / "inventory.json",
                dict(
                    revision=REVISION,
                    seed=42,
                    group=g + 1,
                    parts=parts[g],
                    counts={"prompts": counts[g]},
                    sources=sources[g],
                    pilot_count=len(pilots[g]),
                    candidate_generations=len(MODES) * counts[g],
                    prompt_ids_sha256=hashes[g].hexdigest(),
                ),
            )
        write_json(stage / "split.json", dict(seed=42, total=total, counts=counts))
        stage.rename(SPLIT_ROOT)
    print(SPLIT_ROOT, counts, flush=True)


if __name__ == "__main__":
    split()
