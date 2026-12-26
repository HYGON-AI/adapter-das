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


LAYOUT_BYTES = {"tp8": 51_327_240_332, "08": 52_795_041_932}


MAP_08 = "03d51718b8bd989f237efda4809db3b4ad1ae6b51cd5e5a05850b2fe71472495"

# Workers may write the next record before the preceding newline. Match
# only known starts without consuming them or accepting arbitrary suffixes.
_RECORD_END = r"(?=\b|rank=\d+ GLM54\b|GLM54_C4 EP policy rank=\d+\b)"


def verify_08(log, required):
    # Legacy Decode logs only contain sizes and rank identities. They show
    # agreement between processes, but do not identify a specific placement.
    if "reason=08_placement_required" in log:
        raise ValueError("service rejected the 08 placement")
    ranks = list(range(8))
    if "GLM54 IPC map_hash=" in log:
        rows = re.findall(r"rank=(\d+) GLM54 IPC map_hash=([a-f0-9]{64})" + _RECORD_END, log)
        if sorted(int(r) for r, _ in rows) != ranks or any(h != MAP_08 for _, h in rows):
            raise ValueError("incomplete or mismatched 08 placement digest")
        return "map_hash"
    hits = re.findall(r"GLM54_C4 EP policy rank=(\d+) active=1 reason=auto_08" + _RECORD_END, log)
    if sorted(map(int, hits)) == ranks:
        return "auto_08"
    if required:
        raise ValueError("missing proof of 08 placement on all eight ranks")
    return "unverified"


def check(producer, services, layout="tp8", *, require_08_map=False):
    if require_08_map and layout != "08":
        raise ValueError("--require-08-map requires --layout 08")
    published = bindings(producer.read_text(), "published")
    if not all(row["tensors"] == 2166 and row["nbytes"] == LAYOUT_BYTES[layout]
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
        if layout == "08":
            results[-1]["placement_08"] = verify_08(log, require_08_map)
    return dict(published=published, consumers=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=LAYOUT_BYTES, default="tp8",
                        help="storage size profile (tp8 or static 33 slots). Legacy logs may lack map evidence")
    parser.add_argument("--require-08-map", action="store_true",
                        help="require matching IPC digests or auto_08 on all eight ranks")
    parser.add_argument("producer", type=Path)
    parser.add_argument("services", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.producer, args.services, args.layout, require_08_map=args.require_08_map), indent=2))
