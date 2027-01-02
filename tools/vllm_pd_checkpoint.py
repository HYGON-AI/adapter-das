# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check local safetensors structure before starting a Mooncake P/D pair.

Run outside MODEL: python -m tools.vllm_pd_checkpoint scan MODEL > node.json
Compare together: python -m tools.vllm_pd_checkpoint compare p.json d.json
Header matches do not establish weight content equality. Use --full on both
nodes for the existing two-pass streaming SHA-256 check of whole shard files.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from tools import checkpoint_files
else:
    import checkpoint_files


INDEX = "model.safetensors.index.json"
BITS = {name: bits for bits, names in (
    (4, "F4"), (6, "F6_E2M3 F6_E3M2"),
    (8, "BOOL I8 U8 F8_E4M3 F8_E5M2 F8_E8M0"),
    (16, "I16 U16 F16 BF16"), (32, "I32 U32 F32"), (64, "I64 U64 F64 C64"),
) for name in names.split()}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _header(path):
    # Bound allocations before reading an untrusted length. Avoid payload readahead.
    size = path.stat().st_size
    with path.open("rb", buffering=0) as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError(f"invalid header length: {path.name}")
        header = json.loads(stream.read(length).decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header: {path.name}")
    metadata = header.pop("__metadata__", {})
    if not header or not isinstance(metadata, dict) or not all(
            isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"empty shard or invalid metadata: {path.name}")
    spans = []
    for key, tensor in header.items():
        if not key or not isinstance(tensor, dict):
            raise ValueError(f"invalid tensor entry: {key}")
        shape, dtype, offsets = (tensor.get(k) for k in ("shape", "dtype", "data_offsets"))
        if (not isinstance(dtype, str) or dtype not in BITS
                or not isinstance(shape, list) or not isinstance(offsets, list)
                or len(offsets) != 2 or any(type(i) is not int or i < 0 for i in shape + offsets)
                or math.prod(shape) * BITS[dtype] != (offsets[1] - offsets[0]) * 8):
            raise ValueError(f"invalid dtype, shape or data_offsets: {key}")
        spans.append(offsets)
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError(f"overlap or gap in shard: {path.name}")
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError(f"shard payload size mismatch: {path.name}")
    return header, cursor


def signature(model, *, full=False, workers=1):
    """Return a path-free signature. JSON objects are compared by value."""
    return _inspect(model, full=full, workers=workers)[0]


def scale_index(model):
    """Return a new index for legacy FP8 scale names, never edit the source."""
    return _inspect(model, export="scale-index")[1]


def header_index(model):
    """Export derived fields only if all indexed tensors and shards still exist."""
    return _inspect(model, export="header-index")[1]


def _scale_aliases(mapping, owners):
    # Do not relocate tensors, reinterpret their payload or guess scale direction.
    # The actual tensor names in the headers are authoritative.
    updated = {}
    for key, shard in mapping.items():
        if key not in owners and key.endswith(".scale"):
            key = key.removesuffix(".scale") + ".weight_scale_inv"
        if key in updated:
            raise ValueError(f"duplicate scale alias: {key}")
        updated[key] = shard
    if updated == mapping:
        raise ValueError("no stale .scale aliases in the index")
    return updated


def _inspect(model, *, full=False, workers=1, export=None):
    if not full and workers != 1:
        raise ValueError("parallel hashing requires --full")
    root = Path(model)
    try:
        files = checkpoint_files._files(root)
    except AttributeError as exc:  # _files reads weight_map with dict.get().
        raise ValueError("invalid safetensors index") from exc
    stamps = {k: checkpoint_files._identity(p.stat()) for k, p in files.items()}
    if not any((name in {"tokenizer.json", "vocab.json", "vocab.txt", "tekken.json"}
                or name.endswith((".model", ".tiktoken"))) and path.stat().st_size
               for name, path in files.items()):
        raise ValueError("missing tokenizer vocabulary")
    assets, headers, owners = {}, {}, {}
    asset_bytes = {}
    index = None
    payload = 0
    for name, path in files.items():
        if name.endswith(".safetensors"):
            header, size = _header(path)
            for key in header:
                if key in owners:
                    raise ValueError(f"duplicate tensor across shards: {key}")
                owners[key] = name
            headers[name] = _hash(header)
            payload += size
        elif name.endswith(".json"):
            # Bind the exact buffer we parsed to both full hash passes on
            # this node. Across nodes JSON still compares by value.
            data = path.read_bytes()
            if full:
                asset_bytes[name] = hashlib.sha256(data).hexdigest()
            value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
            del data
            if name == INDEX:
                index = value
                if not isinstance(index, dict) or not isinstance(index.get("metadata", {}), dict):
                    raise ValueError("invalid safetensors index")
            if name in ("config.json", "tokenizer.json") and not isinstance(value, dict):
                raise ValueError(f"invalid checkpoint asset: {name}")
            assets[name] = _hash(value)
        else:
            assets[name] = checkpoint_files._digest(path)
            if full:
                asset_bytes[name] = assets[name]
    if index is None:
        if export:
            raise ValueError(f"{export} requires an existing index")
        if len(headers) != 1 or re.search(r"-\d+-of-\d+\.safetensors$", next(iter(headers))):
            raise ValueError("sharded checkpoint requires model.safetensors.index.json")
    else:
        mapping = index["weight_map"]
        if export == "header-index":
            # Never recover missing keys by dropping them or adopting stray files.
            if mapping.keys() != owners.keys() or set(mapping.values()) != set(headers):
                raise ValueError("tensor or shard inventory differs from index")
            total = index.get("metadata", {}).get("total_size", payload)
            if type(total) is not int or total < 0:
                raise ValueError("invalid index total_size")
            if mapping == owners and total == payload:
                raise ValueError("index already matches shard headers")
            index["weight_map"] = owners
            if total != payload:
                index["metadata"]["total_size"] = payload
        elif export == "scale-index":
            index["weight_map"] = _scale_aliases(mapping, owners)
        if index["weight_map"] != owners:
            raise ValueError("weight_map disagrees with shard headers")
        total = index.get("metadata", {}).get("total_size", payload)
        if type(total) is not int or total != payload:
            raise ValueError("index total_size disagrees with shard payloads")
    result = dict(mode="full" if full else "headers", shards=len(headers), tensors=len(owners),
                  payload_bytes=payload, headers_sha256=_hash(headers), assets_sha256=_hash(assets))
    if full:
        raw = checkpoint_files.fingerprint(root, workers=workers)
        if raw.keys() != files.keys():
            raise ValueError("checkpoint inventory changed during full scan")
        for name, digest in asset_bytes.items():
            if raw[name] != digest:
                raise ValueError(f"checkpoint asset bytes changed during full scan: {name}")
        result["weights_sha256"] = _hash({name: raw[name] for name in headers})
    if stamps != {k: checkpoint_files._identity(p.stat())
                  for k, p in checkpoint_files._files(root).items()}:
        raise ValueError("checkpoint changed during scan")
    return result, index


def compare(left, right):
    for report in (left, right):
        if not isinstance(report, dict) or report.get("mode") not in ("headers", "full"):
            raise ValueError("invalid checkpoint signature")
        hashes = ["headers_sha256", "assets_sha256"]
        if report["mode"] == "full":
            hashes.append("weights_sha256")
        minima = {"shards": 1, "tensors": 1, "payload_bytes": 0}
        if (any(type(report.get(k)) is not int or report[k] < limit for k, limit in minima.items())
                or any(not isinstance(report.get(k), str) or not re.fullmatch("[0-9a-f]{64}", report[k])
                       for k in hashes)):
            raise ValueError("incomplete checkpoint signature")
    mismatch = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    if mismatch:
        raise ValueError("P/D checkpoint mismatch: " + ", ".join(mismatch))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    scan = commands.add_parser("scan")
    scan.add_argument("model", type=Path)
    scan.add_argument("--full", action="store_true", help="stream entire shard files twice")
    scan.add_argument("--workers", type=int, default=1,
                      help="concurrent files for --full, using 8 MiB reads per worker (default 1)")
    scales = commands.add_parser(
        "scale-index", help="emit a separate index for stale .scale names after checking "
        "all tensor names, shard locations and sizes. Never redirect into the source")
    scales.add_argument("model", type=Path)
    rebuild = commands.add_parser(
        "header-index", help="emit a separate index with corrected shard locations and "
        "payload size for an identical tensor and shard inventory. Never redirect into the source")
    rebuild.add_argument("model", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("reports", type=Path, nargs=2)
    args = parser.parse_args()
    try:
        if args.action == "scan":
            print(json.dumps(signature(args.model, full=args.full, workers=args.workers), sort_keys=True))
        elif args.action in ("scale-index", "header-index"):
            emit = scale_index if args.action == "scale-index" else header_index
            print(json.dumps(emit(args.model), sort_keys=True, allow_nan=False))
        else:
            p, d = (json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
                    for path in args.reports)
            compare(p, d)
            print("Full shard hashes and assets match" if p["mode"] == "full"
                  else "Headers and assets match. Weight contents were not checked.")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
