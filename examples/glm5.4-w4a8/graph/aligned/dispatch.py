# SPDX-License-Identifier: Apache-2.0
"""Partition the requested batches before allocating any GPUs."""

from buckets import Bucket, groups


def jobs(raw, mode):
    if mode not in ("full", "long", "check"):
        raise ValueError("mode must be full, long or check")
    if raw == "sweep":
        if mode != "check":
            raise ValueError("sweep is the aligned BS8..128 check, with BS64 separately frozen")
        return [("dynamic", "sweep", mode)]
    batches = list(map(int, raw.split(",")))
    if not batches or len(set(batches)) != len(batches):
        raise ValueError("use distinct request counts")
    for b in batches:
        Bucket.for_batch(b)
    other = [b for b in batches if b != 64]
    result = []
    if other:
        standard = []
        for m, bs in groups(other).items():
            # Per-width process isolation for large USERPTR arenas. The native
            # graph and Lt libraries retain memory after each individual run.
            if mode != "check" and m >= 13:
                result.append((f"large{m}", ",".join(map(str, bs)), mode))
            else:
                standard.extend(bs)
        if standard:
            result.append(("dynamic", ",".join(map(str, standard)), mode))
    if 64 in batches:
        result.append(("fixed", "64", "winner"))
    return result


def main():
    import argparse
    import json
    import os
    import subprocess
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("batches", help="comma-separated global batch sizes, or sweep")
    parser.add_argument("mode", choices=("full", "check", "long"), default="check", nargs="?")
    args = parser.parse_args()
    try:
        work = jobs(args.batches, args.mode)
    except ValueError as error:
        parser.error(str(error))
    os.umask(0o077)
    root = args.output.resolve()
    root.mkdir()
    (root / "runs.json").write_text(json.dumps(work, indent=2) + "\n")
    script = Path(__file__).with_name("replay.sh").resolve()
    for folder, batches, trial in work:
        workdir = root / folder
        workdir.mkdir()
        print(f"{folder} BS={batches} {trial}", flush=True)
        with (workdir / "bench.log").open("x") as log:
            proc = subprocess.run(
                ["bash", str(script), batches, trial],
                cwd=workdir,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(os.environ, BATCH_ROOT=str(workdir)),
            )
        (workdir / "bench.exit").write_text(f"{proc.returncode}\n")
        if proc.returncode:
            raise SystemExit(f"replay failed, see {workdir / 'bench.log'}")


if __name__ == "__main__":
    main()
