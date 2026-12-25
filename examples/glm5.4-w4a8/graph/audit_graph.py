# SPDX-License-Identifier: Apache-2.0
"""Recompute Graph TPOT and throughput from all eight rank receipts."""

import hashlib
import json
from pathlib import Path
import struct
import sys

import math

folder = Path(sys.argv[1])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(name):
    return json.loads((folder / name).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


log = (folder / "graphs.log").read_text(errors="replace")
require((folder / "graphs.exit").read_text().strip() == "0", "graph process failed")
require((folder / "unit.exit").read_text().strip() == "0", "unit checks failed")
require(log.count("GLM54 IPC bound=") >= 8, "incomplete weight mapping")
batches = [int(b) for b in sys.argv[2:]]
require(
    batches
    and [int(l.split()[1]) for l in log.splitlines() if l.startswith("BEGIN ")]
    == batches,
    "unexpected dispatch",
)
require(log.count("CAPTURE complete") == len(batches), "missing capture")
require(
    set(folder.glob("bs*.json")) == {folder / f"bs{b}.json" for b in batches},
    "unexpected results",
)


def audit(b):
    checked = b == 8
    if checked:
        require(
            "PASS full-step graph eager comparison" in log, "missing Eager verification"
        )
    result = load(f"bs{b}.json")
    size = 147456 * 576 * 78 * ((b + 7) // 8)
    require(f"COMPLETE {b} " in log, "incomplete measurement")
    require(log.count(f"USERPTR {size} bytes") >= 8, "incomplete history")
    if not checked:
        require(f"GRAPH ready {b} eager_checks=0" in log, "missing graph warmup")
    hashes = set()
    measurements = []
    for rep in (1, 2):
        ids = load(f"ids{b}_{rep}.json")
        require(
            len(ids) == 1024
            and all(len(row) == b and all(0 <= i < 154880 for i in row) for row in ids),
            "truncated output",
        )
        digest = sha(b"".join(struct.pack(f"<{b}q", *row) for row in ids))
        hashes.add(digest)
        seconds = []
        for rank in range(8):
            row = load(f"b{b}_r{rank}_{rep}.json")
            require(
                row in [pair[rep - 1] for pair in result["workers"]], "missing receipt"
            )
            for key, expected in dict(
                rank=rank,
                batch=b,
                repeat=rep,
                history=147456,
                main_bytes=size,
                indices=21,
                mla=106,
                swa=28,
                graph_replays=1024,
                graph_eager_checks=10 if checked else 0,
                tokens=(b * 1024),
                steps=1024,
                sha256=digest,
            ).items():
                require(row[key] == expected, (rank, rep, key))
            seconds.append(row["seconds"])
        duration = max(seconds)
        require(all(math.isfinite(t) and t > 0 for t in seconds), "duration")
        measurements.append(
            dict(
                round=rep,
                seconds=duration,
                tokens=(b * 1024),
                output_tps=(b * 1024) / duration,
                mean_tpot_ms=duration * 1000 / 1024,
                per_request_tps=1024 / duration,
                sha256=digest,
            )
        )
    require(
        len(hashes) == 1 and measurements[1]["seconds"] == result["seconds"],
        "round mismatch",
    )
    require(
        len(result["workers"]) == 8 and result["batch"] == b, "worker count or batch"
    )
    require(
        math.isclose(measurements[1]["output_tps"], result["output_tps"])
        and math.isclose(measurements[1]["mean_tpot_ms"], result["tpot_ms"]),
        "incorrect summary",
    )
    return measurements


print(json.dumps({b: audit(b) for b in batches}, indent=2))
