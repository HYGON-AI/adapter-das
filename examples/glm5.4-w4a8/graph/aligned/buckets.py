# SPDX-License-Identifier: Apache-2.0
"""Shape and capacity policy for fixed-owner DP8 flows. No accelerator imports."""

import itertools
from dataclasses import dataclass

DP = 8
MAX_WIDTH = 16
MAX_BATCH = DP * MAX_WIDTH
HISTORY = 147456
STEPS = 1024


@dataclass(frozen=True)
class Bucket:
    width: int

    def __post_init__(self):
        if type(self.width) is not int or not 1 <= self.width <= MAX_WIDTH:
            raise ValueError("supported DP8 width is 1..16")

    @classmethod
    def for_batch(cls, batch):
        if type(batch) is not int or not DP <= batch <= MAX_BATCH or batch % DP:
            raise ValueError(f"BS must be a multiple of {DP} in [{DP}, {MAX_BATCH}], got {batch!r}")
        return cls(batch // DP)

    @classmethod
    def for_count(cls, count):
        """Only for scheduling real work into aligned physical slots."""
        if type(count) is not int or not 1 <= count <= MAX_BATCH:
            raise ValueError(f"active requests must be in [1, {MAX_BATCH}]")
        return cls.for_batch(((count + DP - 1) // DP) * DP)

    @property
    def size(self):
        return DP * self.width

    @property
    def cap(self):
        return ((self.size + 127) // 128) * 128

    @property
    def expected_m(self):
        return (self.size + 31) // 32

    @property
    def ipc(self):
        # Keep the large-history buckets off the IPC polling barrier.
        return self.width <= 12

    @property
    def tile(self):
        return 256 if self.width <= 2 else 512 if self.width <= 8 else 1024 if self.width <= 12 else 2048

    @property
    def rotary_rows(self):
        return (self.width + 3) // 4 * 4

    def local(self, active, rank):
        if not 0 <= rank < DP or not 0 <= active <= self.size:
            raise ValueError("bad rank or active row count")
        return max(0, min(self.width, active - self.width * rank))

    def host_bytes(self, history):
        if history < 2048 or history % 64:
            raise ValueError("need aligned host history")
        return self.width * 78 * history * 576

    def live_bytes(self, peak, rank, history):
        return self.local(peak, rank) * (self.host_bytes(history) // self.width)

    def gpu_bytes(self, history, steps):
        # Reserve both frame parities and 1 GiB for graph/scratch space.
        self.host_bytes(history)
        if not 1 <= steps <= STEPS:
            raise ValueError("invalid steps")
        per_row = (
            (history + steps) * 256 * 21
            + steps * 576 * 78
            + 128 * 576 * 28
            + 2 * 576 * (78 * 2048 + 28 * 128)
        )
        return self.width * per_row + (1 << 30)

    def validate_schedule(self, counts):
        if (
            not counts
            or len(counts) > STEPS
            or any(type(n) is not int or not 1 <= n <= self.size for n in counts)
        ):
            raise ValueError("invalid graph replay schedule")
        if any(b > a for a, b in itertools.pairwise(counts)):
            raise ValueError("growing a live prefix requires reset and new history")


def groups(batches):
    if not batches or len(set(batches)) != len(batches):
        raise ValueError("expected distinct global batch sizes")
    out = {}
    for b in batches:
        if b == 64:
            raise ValueError("use the separate frozen winner for BS64")
        out.setdefault(Bucket.for_batch(b).width, []).append(b)
    return out


@dataclass(frozen=True)
class EvaluationBatch:
    start: int
    count: int
    bucket: Bucket

    @property
    def indices(self):
        return tuple(range(self.start, self.start + self.count)) + (None,) * (self.bucket.size - self.count)

    def answers(self, rows):
        if len(rows) != self.bucket.size:
            raise ValueError("expected one result per physical slot")
        return [(i, answer) for i, answer in zip(self.indices, rows, strict=True) if i is not None]


def evaluation_batches(total, batch):
    """Keep original dataset indices. Only the final physical batch may have blanks."""
    Bucket.for_batch(batch)
    if type(total) is not int or total < 0:
        raise ValueError("invalid task count")
    return [
        EvaluationBatch(start, min(batch, total - start), Bucket.for_count(min(batch, total - start)))
        for start in range(0, total, batch)
    ]
