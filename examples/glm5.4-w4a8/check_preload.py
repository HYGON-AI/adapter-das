# SPDX-License-Identifier: Apache-2.0
"""Compare the producer and one or more service logs, without accessing GPUs."""
import argparse
import json
import re
from pathlib import Path


def bindings(log, source):
    rows = re.findall(r"rank=(\d+) GLM54 " + source + r"=(\d+) bytes=(\d+) id=([a-f0-9]{12})", log)
    if len(rows) != 8 or {int(row[0]) for row in rows} != set(range(8)):
        raise ValueError(f"incomplete or duplicate ranks for {source}")
    if len({row[-1] for row in rows}) != 8:
        raise ValueError("duplicate rank identities")
    return {rank: dict(tensors=int(n), nbytes=int(size), identity=stamp)
            for rank, n, size, stamp in sorted(rows)}


def check(producer, services):
    published = bindings(producer.read_text(), "published")
    if not all(row["tensors"] == 2166 and row["nbytes"] == 51327240332
               for row in published.values()):
        raise ValueError("unexpected GLM54 W4A8 layout")
    results = []
    for path in services:
        log = path.read_text()
        if bindings(log, "IPC bound") != published:
            raise ValueError(f"{path}: rank layout or cache identity mismatch")
        if any(s in log for s in ("loaded physical layer", "falling back to disk", "GLM54 published=")):
            raise ValueError(f"{path}: disk load")
        if "zero_copy" not in log or "Application startup complete" not in log:
            raise ValueError(f"{path}: no ready zero-copy service")
        samples = re.findall(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", log)
        if len(samples) != 8:
            raise ValueError(f"{path}: expected eight model runner measurements")
        results.append(dict(service=path.name, max_worker_gib=max(float(g) for g, t in samples),
                            max_load_seconds=max(float(t) for g, t in samples)))
    return dict(published=published, consumers=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("producer", type=Path)
    parser.add_argument("services", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.producer, args.services), indent=2))
