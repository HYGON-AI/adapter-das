# SPDX-License-Identifier: Apache-2.0
"""Check DTK wheel device images on a CPU host, independently of build logs."""

import argparse
import json
import re
import struct
import zipfile
import zlib
from pathlib import Path

MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
MODULES = {
    "sgl_kernel": ("native_ops", "hisparse_ops", "hisparse_private", "dsv41_int8_ops"),
    "vllm": ("_C_stable_libtorch", "_moe_C_stable_libtorch"),
}


def fatbin(elf):
    """ELF64 little-endian section table. Ignore host symbols and string literals."""
    if not elf.startswith(b"\x7fELF\x02\x01"):
        raise ValueError("expected a little-endian ELF64 library")
    table, = struct.unpack_from("<Q", elf, 40)
    size, count, index = struct.unpack_from("<HHH", elf, 58)
    if size < 64 or index >= count or table + count * size > len(elf):
        raise ValueError("invalid ELF section table")

    def section(i):
        base = table + i * size
        offset, length = struct.unpack_from("<QQ", elf, base + 24)
        if offset + length > len(elf):
            raise ValueError("truncated ELF section")
        return elf[offset:offset + length]

    names = section(index)
    matches = []
    for i in range(count):
        start, = struct.unpack_from("<I", elf, table + i * size)
        if names.startswith(b".hip_fatbin\0", start):
            matches.append(i)
    if len(matches) != 1:
        raise ValueError("expected one .hip_fatbin section")
    return section(matches[0])


def bundle(data):
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("expected a Clang offload bundle")
    count, = struct.unpack_from("<Q", data, len(MAGIC))
    cursor = len(MAGIC) + 8
    end = cursor
    targets = set()
    for _ in range(count):
        offset, length, width = struct.unpack_from("<QQQ", data, cursor)
        cursor += 24
        name = bytes(data[cursor:cursor + width]).decode("ascii")
        cursor += width
        if cursor > len(data) or offset + length > len(data):
            raise ValueError("truncated bundle descriptor or image")
        end = max(end, offset + length)
        if name.startswith("host-"):
            continue
        match = re.fullmatch(r"hip(?:v\d+)?-amdgcn-amd-amdhsa--(gfx[0-9a-f]+)(?::.*)?", name)
        if not match or length < 64 or data[offset:offset + 4] != b"\x7fELF":
            raise ValueError(f"invalid HIP image {name!r}")
        targets.add(match[1])
    if not targets:
        raise ValueError("empty HIP bundle")
    return targets, end


def inspect_section(data, required):
    """Check every translation unit, including compressed DTK AI LLVM bundles."""
    offset = count = 0
    common = None
    while offset < len(data):
        if not data[offset]:
            offset += 1
            continue
        part = memoryview(data)[offset:]
        if part[:4] == b"CCOB":
            version, method, length, expected = struct.unpack_from("<HHQQ", part, 4)
            if (version, method) != (3, 0) or not 32 < length <= len(part):
                raise ValueError("unsupported or truncated CCOB header")
            raw = zlib.decompress(part[32:length])
            if len(raw) != expected:
                raise ValueError("incorrect CCOB decompressed length")
            targets, _ = bundle(raw)
        else:
            targets, length = bundle(part)
        if required - targets:
            raise ValueError(f"bundle {count} missing {sorted(required - targets)}")
        common = targets if common is None else common & targets
        count += 1
        offset += length
    if not common:
        raise ValueError("no targets common to all bundles")
    return {"bundles": count, "targets": sorted(common)}


def inspect_wheel(wheel, required):
    package = wheel.name.split("-", 1)[0]
    if package not in MODULES:
        raise ValueError(f"unsupported wheel {wheel.name}")
    results = {}
    with zipfile.ZipFile(wheel) as archive:
        for module in MODULES[package]:
            files = [p for p in archive.namelist()
                     if p.startswith(f"{package}/{module}.") and p.endswith(".so")]
            if len(files) != 1:
                raise ValueError(f"expected one shared library for {module}")
            try:
                results[files[0]] = inspect_section(fatbin(archive.read(files[0])), required)
            except (ValueError, struct.error, zlib.error) as exc:
                raise ValueError(f"{files[0]}: {exc}") from exc
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("wheels", type=Path, nargs="+")
    args = parser.parse_args()
    targets = set(filter(None, re.split(r"[;,\s]+", args.targets)))
    if not targets or not all(re.fullmatch(r"gfx[0-9a-f]+", t) for t in targets):
        parser.error("expected a list of gfx architecture names")
    for wheel in args.wheels:
        print(json.dumps({wheel.name: inspect_wheel(wheel, targets)}, sort_keys=True))


if __name__ == "__main__":
    main()
