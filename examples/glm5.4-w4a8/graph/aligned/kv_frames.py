# SPDX-License-Identifier: Apache-2.0
"""Persistent double-buffered pages for the fixed-owner DP8 runner."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=32)
def fp8_metadata(device, stream, batch, length):
    from hcu_vllm_das.parallel.glm54_decode import flashmla

    table, lens, _ = flashmla.batch_metadata(device, stream, batch, length)
    tile, splits = flashmla.flash_mla.get_mla_decoding_metadata_dense_fp8(lens, 64, 1)
    return table, lens, tile, splits


@triton.jit
def restore(raw, FP8: tl.constexpr):
    if FP8:
        return raw
    else:
        return raw.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)


@triton.jit
def fill_main(
    Host,
    Tail,
    Ids,
    Match,
    Frames,
    Step,
    Local,
    H: tl.constexpr,
    STEPS: tl.constexpr,
    PITCH: tl.constexpr,
    BATCH: tl.constexpr,
    PAGE: tl.constexpr,
    HOST_ONLY: tl.constexpr,
    FP8: tl.constexpr,
):
    i = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.arange(0, 1024)
    parity = tl.load(Step) % 2
    row = tl.load(Ids + b * PAGE + i)
    if Local is not None:  # noqa: SIM102 - specialize away the pointer load
        if b >= tl.load(Local):
            dst = Frames + (((parity * BATCH + b) * PITCH + i) * 576 + c)
            tl.store(dst, 0, c < 576)
            return
    if HOST_ONLY:  # noqa: SIM102 - Triton constexpr
        if row >= H:
            return
    match = tl.load(Match + b * PAGE + i)
    if match >= 0:
        src = Frames + (((1 - parity) * BATCH + b) * PITCH + match) * 576 + c
        value = tl.load(src, c < 576, 0)
    else:
        if row < H:
            raw = tl.load(Host + (b * H + row) * 576 + c, c < 576, 0)
        else:
            raw = tl.load(Tail + (b * STEPS + row - H) * 576 + c, c < 576, 0)
        value = restore(raw, FP8)
    out = Frames + ((parity * BATCH + b) * PITCH + i) * 576 + c
    tl.store(out, value, c < 576)


@triton.jit
def fill_tail(
    Tail,
    Ids,
    Frames,
    Step,
    PREFIX: tl.constexpr,
    STEPS: tl.constexpr,
    PITCH: tl.constexpr,
    BATCH: tl.constexpr,
    PAGE: tl.constexpr,
    FP8: tl.constexpr,
):
    i = tl.program_id(0)
    b = tl.program_id(1)
    row = tl.load(Ids + b * PAGE + i)
    if row >= PREFIX:
        cols = tl.arange(0, 1024)
        parity = tl.load(Step) % 2
        src = Tail + (b * STEPS + row - PREFIX) * 576 + cols
        raw = tl.load(src, cols < 576, 0)
        dest = Frames + ((parity * BATCH + b) * PITCH + i) * 576 + cols
        tl.store(dest, restore(raw, FP8), cols < 576)


@triton.jit
def append_window(Window, Order, Frames, Step, BATCH: tl.constexpr, PAGE: tl.constexpr, FP8: tl.constexpr):
    i = tl.program_id(0)
    b = tl.program_id(1)
    c = tl.arange(0, 1024)
    parity = tl.load(Step) % 2
    row = tl.load(Order + i)
    src = Window + (b * 128 + row) * 576 + c
    value = restore(tl.load(src, c < 576, 0), FP8)
    out = Frames + ((parity * BATCH + b) * (PAGE + 128) + PAGE + i) * 576 + c
    tl.store(out, value, c < 576)


@triton.jit
def _packed_main(
    Host,
    Tail,
    Ids,
    Match,
    Frames,
    Step,
    Local,
    H: tl.constexpr,
    STEPS: tl.constexpr,
    PITCH: tl.constexpr,
    BATCH: tl.constexpr,
    PAGE: tl.constexpr,
    HOST_ONLY: tl.constexpr,
    TAIL_ONLY: tl.constexpr,
):
    # Four independent rows per program, 144 int32 words per FP8 row.
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    b = tl.program_id(1)
    col = tl.arange(0, 256)[None, :]
    parity = tl.load(Step) % 2
    if Local is not None:  # noqa: SIM102 - specialize away the pointer load
        if b >= tl.load(Local):
            if not TAIL_ONLY:
                empty = Frames + (((parity * BATCH + b) * PITCH + i[:, None]) * 144 + col)
                tl.store(empty, tl.full((4, 256), 0, tl.int32), col < 144)
            return
    pos = b * PAGE + i
    row = tl.load(Ids + pos)
    history = row < H
    dst = Frames + (((parity * BATCH + b) * PITCH + i[:, None]) * 144 + col)
    # Prefetch and tail repair can run concurrently. Neither may write the
    # other stream's lanes, including when both kinds occur in one quartet.
    if not TAIL_ONLY:
        match = tl.load(Match + pos)
        hit = match >= 0
        old = Frames + (((1 - parity) * BATCH + b) * PITCH + match[:, None]) * 144 + col
        host = Host + (b * H + row[:, None]) * 144 + col
        value = tl.load(old, hit[:, None] & (col < 144), 0)
        value |= tl.load(host, (history & ~hit)[:, None] & (col < 144), 0)
    if not HOST_ONLY:
        tail = Tail + (b * STEPS + row[:, None] - H) * 144 + col
        tail_value = tl.load(tail, (~history)[:, None] & (col < 144), 0)
    if HOST_ONLY:
        tl.store(dst, value, history[:, None] & (col < 144))
    elif TAIL_ONLY:
        tl.store(dst, tail_value, (~history)[:, None] & (col < 144))
    else:
        tl.store(dst, value | tail_value, col < 144)


@triton.jit
def _packed_window(Window, Order, Frames, Step, Local, BATCH: tl.constexpr, PAGE: tl.constexpr):
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    b = tl.program_id(1)
    col = tl.arange(0, 256)[None, :]
    parity = tl.load(Step) % 2
    row = tl.load(Order + i)
    src = Window + (b * 128 + row[:, None]) * 144 + col
    out = Frames + ((parity * BATCH + b) * (PAGE + 128) + PAGE + i[:, None]) * 144 + col
    if Local is not None:  # noqa: SIM102 - specialize away the pointer load
        if b >= tl.load(Local):
            tl.store(out, tl.full((4, 256), 0, tl.int32), col < 144)
            return
    tl.store(out, tl.load(src, col < 144, 0), col < 144)


@triton.jit
def _index_previous(Previous, Reverse, H: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = tl.load(Previous + b * K + i)
    # TopK selects distinct positions. Tail and reset sentinels never enter
    # the reverse index, so they cannot overwrite a valid host entry.
    tl.store(Reverse + b * H + row, i, row < H)


@triton.jit
def _lookup_previous(Previous, Reverse, Ids, Match, H: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = tl.load(Ids + b * K + i)
    pos = tl.load(Reverse + b * H + row, row < H, 0)
    # Reverse is shared across index groups and never cleared. A stale slot
    # is usable only if this group's previous TopK still has that exact ID.
    old = tl.load(Previous + b * K + pos)
    tl.store(Match + b * K + i, tl.where((row < H) & (old == row), pos, -1))


class KVFrames:
    def __init__(self, runner, *, fp8=False, packed=False, direct=False):
        if packed and not fp8:
            raise ValueError("packed KV frames require native FP8 MLA")
        self.packed = packed
        self.direct = direct
        self.batch = runner.phase.width
        self.prefix = runner.prefix
        self.steps = runner.steps
        self.device = runner.device
        self.fp8 = fp8
        if packed:
            for banks, length in ((runner.main, self.prefix), (runner.tail, self.steps), (runner.swa, 128)):
                for x in banks.values():
                    size = (
                        runner.bucket.local(runner.reference_size, runner.rank)
                        if banks is runner.main
                        else self.batch
                    )
                    shape = (size, length, 576) if size else (1, 1, 576)
                    if (
                        x.dtype != torch.uint8
                        or x.shape != shape
                        or not x.is_contiguous()
                        or x.storage_offset() % 4
                    ):
                        raise ValueError("expected aligned, contiguous FP8 bytes [batch, rows, 576]")
        self.descale = torch.ones(1, dtype=torch.float32, device=self.device) if fp8 else None
        self.count = 2048
        self.windows = {slot - 28 for slot in runner.swa}
        self.frames = {
            slot: torch.empty(
                (2, self.batch, self.count + (128 if slot in self.windows else 0), 576),
                dtype=torch.uint8 if fp8 else torch.bfloat16,
                device=self.device,
            )
            for slot in runner.tail
        }
        shape = (len(runner.keys), self.batch, self.count)
        self.old_ids = torch.empty(shape, dtype=torch.int32 if direct else torch.long, device=self.device)
        if direct:
            self.reverse = torch.zeros((self.batch, self.prefix), dtype=torch.int32, device=self.device)
        else:
            self.old_order = torch.zeros_like(self.old_ids)
            self.sequential = torch.arange(self.count, device=self.device)
        self.ready = {}
        self.groups = []
        for slot in runner.main:
            if slot in runner.keys:
                self.groups.append([])
            self.groups[-1].append(slot)
        self.reset()

    def reset(self):
        self.old_ids.fill_(self.prefix + self.steps)

    def begin(self, step):
        self.matches = {}
        self.tables = {}
        self.step = step

    def register(self, ids, index, *, ordered=False):
        if (
            ids.shape != (self.batch, self.count)
            or ids.device != self.old_ids.device
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected one device TopK row per request")
        torch._assert_async(((ids >= 0) & (ids < self.prefix + self.step + 1)).all(), "invalid selected row")
        old_ids = self.old_ids[index]
        if self.direct:
            # Register runs on the main stream. Prefetch consumes only the
            # materialized matches, never the reusable reverse index.
            grid = (self.count // 256, self.batch)
            match = torch.empty_like(old_ids)
            _index_previous[grid](old_ids, self.reverse, self.prefix, self.count)
            _lookup_previous[grid](old_ids, self.reverse, ids.contiguous(), match, self.prefix, self.count)
            self.matches[id(ids)] = match
            old_ids.copy_(ids)
            return
        old_order = self.old_order[index]
        pos = torch.searchsorted(old_ids, ids.contiguous()).clamp_max_(self.count - 1)
        hit = (old_ids.gather(1, pos) == ids) & (ids < self.prefix)
        self.matches[id(ids)] = torch.where(hit, old_order.gather(1, pos), -1)
        if ordered:
            old_ids.copy_(ids)
            old_order.copy_(self.sequential)
        else:
            sorted_ids, indices = ids.sort(dim=1)
            old_ids.copy_(sorted_ids)
            old_order.copy_(indices)

    def _copy_packed(self, runner, bank, selected, *, host_only=False, tail_only=False):
        frames = self.frames[bank]
        _packed_main[(self.count // 4, self.batch)](
            runner.main[bank].view(torch.int32),
            runner.tail[bank].view(torch.int32),
            selected.contiguous(),
            self.matches[id(selected)],
            frames.view(torch.int32),
            self.step,
            runner.local_live,
            self.prefix,
            self.steps,
            frames.size(2),
            self.batch,
            self.count,
            host_only,
            tail_only,
        )
        return frames

    def main_pages(self, runner, slot, selected, *, host_only=False):
        if self.packed:
            return self._copy_packed(runner, slot, selected, host_only=host_only)
        frames = self.frames[slot]
        fill_main[(self.count, self.batch)](
            runner.main[slot],
            runner.tail[slot],
            selected.contiguous(),
            self.matches[id(selected)],
            frames,
            self.step,
            runner.local_live,
            self.prefix,
            self.steps,
            frames.size(2),
            self.batch,
            self.count,
            host_only,
            self.fp8,
        )
        return frames

    def prefetch(self, runner, index, selected, stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for slot in self.groups[index]:
                if slot not in self.ready:
                    self.ready[slot] = torch.cuda.Event()
                self.main_pages(runner, slot, selected, host_only=True)
                self.ready[slot].record(stream)

    def update(self, runner, slot, bank, selected, *, prefetched=False):
        frames = self.frames[bank]
        if slot != bank:
            # First visit populated this step's same selected main pages.
            if self.packed:
                _packed_window[(32, self.batch)](
                    runner.swa[slot].view(torch.int32),
                    runner.window_order,
                    frames.view(torch.int32),
                    self.step,
                    runner.local_live,
                    self.batch,
                    self.count,
                )
                return frames
            append_window[(128, self.batch)](
                runner.swa[slot],
                runner.window_order,
                frames,
                self.step,
                self.batch,
                self.count,
                self.fp8,
            )
        elif prefetched:
            if self.packed:
                return self._copy_packed(runner, bank, selected, tail_only=True)
            fill_tail[(self.count, self.batch)](
                runner.tail[bank],
                selected.contiguous(),
                frames,
                self.step,
                self.prefix,
                self.steps,
                frames.size(2),
                self.batch,
                self.count,
                self.fp8,
            )
        else:
            return self.main_pages(runner, bank, selected)
        return frames

    def metadata(self, frames, length):
        pitch = frames.size(2)
        key = (pitch, length)
        if key not in self.tables:
            blocks = pitch // 64
            from hcu_vllm_das.parallel.glm54_decode import flashmla

            metadata = fp8_metadata if self.fp8 else flashmla.batch_metadata
            table, *schedule = metadata(
                self.device, torch.cuda.current_stream().cuda_stream, self.batch, length
            )
            if pitch != length:
                correction = torch.arange(self.batch, device=self.device, dtype=torch.int32)
                table = table + correction[:, None] * ((pitch - length) // 64)
            parity = (self.step % 2).to(torch.int32)
            self.tables[key] = (table + parity * (self.batch * blocks), *schedule)
        return self.tables[key]
