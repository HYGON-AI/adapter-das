# SPDX-License-Identifier: Apache-2.0
"""Online request-owned HiSparse storage for GLM's DecodeBench workload.

The connector owns immutable, independently backed history. DSA stays paged
in vLLM order. A worker can reorder, retire and refill individual requests.
"""
import torch
import triton
import triton.language as tl

from hcu_vllm_das.parallel.minimax31_hisparse import MappedHostStorage

from .hs_numa import coordinated_history
from .hs_profile import history_stride

PREFIX = 147455   # The anchor at 147455 is computed, not imported.
STRIDE = 147456
TAIL = 1028
RING = 132        # 128 live keys plus four speculative writes.
TOP = 2048


class Owners:
    """Scheduler-side leases, independent of input batch rows and graph padding."""
    def __init__(self, count, prefix=PREFIX):
        self.prefix = prefix
        self.count = count
        self.live = {}

    def update(self, finished, fills):
        live = {k: v for k, v in self.live.items() if k not in finished}
        free = sorted(set(range(self.count)) - set(live.values()), reverse=True)
        allocated = {}
        for key, (groups, tokens) in fills.items():
            if tokens != self.prefix or not free or key in live or len(groups) != 1 or not groups[0]:
                raise ValueError("Invalid or repeated HiSparse request")
            allocated[key] = live[key] = free.pop()
        self.live = live
        return allocated


@triton.jit
def _bind_page(Host, Pointers):
    # Use the runtime-resolved device address, not the CPU virtual address.
    tl.store(Pointers, Host.to(tl.int64))


def bind_history(storage, pointers):
    for i, page in enumerate(storage):
        _bind_page[(1,)](page, pointers[i:i+1])
    torch.cuda.synchronize()
    if not pointers.ne(0).all().item() or len(set(pointers.tolist())) != len(storage):
        raise RuntimeError("Invalid USERPTR device mappings")


@triton.jit
def _match(Selected, Owner, Previous, Reverse, Match, H: tl.constexpr, K: tl.constexpr):
    # As in aligned/kv_frames.py, validate reverse lookups against exact old IDs.
    q = tl.program_id(1)
    lane = tl.load(Owner + q)
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = tl.load(Selected + q * K + i)
    live = (lane >= 0) & (row >= 0) & (row < H)
    at = tl.load(Reverse + lane * H + row, live, 0)
    old = tl.load(Previous + lane * K + at, live, -1)
    tl.store(Match + q * K + i, tl.where(live & (old == row), at, -1))


@triton.jit
def _remember(Selected, Owner, First, Previous, Reverse, H: tl.constexpr, K: tl.constexpr):
    # Only one query writes the NEXT frame. All verifier rows read the old one.
    q = tl.program_id(1)
    lane = tl.load(Owner + q)
    if not tl.load(First + q):
        return
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    row = tl.load(Selected + q * K + i)
    tl.store(Previous + lane * K + i, row)
    tl.store(Reverse + lane * H + row, i, (row >= 0) & (row < H))


@triton.jit
def _read(Host, Tail, Hot, Owner, First, Side, Ids, Match, Output,
          H: tl.constexpr, PITCH: tl.constexpr, STEPS: tl.constexpr, K: tl.constexpr,
          UPDATE: tl.constexpr, Window=None, Rows=None, JOIN: tl.constexpr = False):
    # Packed 576-byte wire rows, four candidates per program (aligned/kv_frames).
    q = tl.program_id(1)
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    lane = tl.load(Owner + q)
    col = tl.arange(0, 256)[None, :]
    width: tl.constexpr = K + 128 if JOIN else K
    dst = Output + ((q * width + i[:, None]) * 144 + col)
    if lane < 0:
        tl.store(dst, tl.full((4, 256), 0, tl.int32), col < 144)
        return
    if JOIN:
        if tl.program_id(0) >= K // 4:
            source = tl.load(Rows + q * 128 + i - K)
            val = tl.load(Window + source[:, None] * 144 + col, col < 144, 0)
            tl.store(dst, val, col < 144)
            return
    side = tl.load(Side + lane)
    at = tl.load(Ids + q * K + i)
    old = tl.load(Match + q * K + i)
    prev = Hot + (((lane * 2 + side) * K + old[:, None]) * 144 + col)
    base = tl.load(Host).to(tl.pointer_type(tl.int32))
    src = base + ((lane * PITCH + at[:, None]) * 144 + col)
    end = Tail + ((lane * STEPS + at[:, None] - H) * 144 + col)
    history = (at >= 0) & (at < H)
    hit = history & (old >= 0)
    val = tl.load(prev, hit[:, None] & (col < 144), 0)
    val |= tl.load(src, (history & ~hit)[:, None] & (col < 144), 0)
    val |= tl.load(end, ((at >= H) & (at < H + STEPS))[:, None] & (col < 144), 0)
    tl.store(dst, val, col < 144)
    if UPDATE:
        if tl.load(First + q):
            nxt = Hot + (((lane * 2 + 1 - side) * K + i[:, None]) * 144 + col)
            tl.store(nxt, val, col < 144)


@triton.jit
def _flip(Owner, First, Side):
    q = tl.program_id(0)
    if tl.load(First + q):
        lane = tl.load(Owner + q)
        tl.store(Side + lane, 1 - tl.load(Side + lane))


@triton.jit
def _save_prefix(Host, Current, Owner, Position, ROW: tl.constexpr,
                 STRIDE_HOST: tl.constexpr, H: tl.constexpr):
    q = tl.program_id(0)
    lane = tl.load(Owner + q)
    pos = tl.load(Position + q)
    if (lane >= 0) & (pos < H):
        col = tl.arange(0, 1024)
        data = tl.load(Current + q * ROW + col, col < 576, 0)
        base = tl.load(Host).to(tl.pointer_type(tl.uint8))
        tl.store(base + (lane * STRIDE_HOST + pos) * 576 + col, data, col < 576)


class SparseStore:
    def __init__(self, runner, count, *, real=False, fast=False, lock=False, hip=False, wide=False, verify=4):
        if verify not in (4, 6) or (verify == 6 and not wide):
            raise ValueError("Unsupported HiSparse verification width")
        self.full_width = count * verify
        self.tail_size = 1024 + verify
        self.ring = 128 + verify
        pad = self.full_width if wide else 16
        if wide and (not fast or count not in (8,12,16)):
            raise ValueError("wide HiSparse requires fast kernels and 8 owners by default (16 for 4K device history)")
        self.wide = wide
        if hip and lock:
            raise ValueError("choose only one history pinning mode")
        self.hip = hip
        self.lock = lock
        self.fast = fast
        # Short real prompts compute all rows and write the first 16 to USERPTR.
        # A separate consumer is required so benchmark history remains immutable.
        self.real = real
        self.stride = 128 if real else history_stride(runner.limit)
        self.prefix = 16 if real else self.stride - 1
        from .hs_profile import enabled
        short = self.stride == 4096 and fast and wide and verify == 4 and not lock
        self.device_history = not real and enabled("GLM54_KV_DEVICE", short)
        if self.device_history and (self.stride > 65536 or lock):
            raise ValueError("Device history exceeds the tested upper bound or requests host locking")
        self.direct = self.device_history and fast and wide and verify == 4
        if count==12 and not (wide and fast and verify==4 and not self.device_history and self.stride==65536):
            raise ValueError("12 owners require 64K host history")
        if count==16 and not (self.direct and self.stride==4096):
            raise ValueError("16 owners require short device-resident MTP3 histories")
        self.count = count
        self.keys = runner.index_pages
        device = runner.text.emb.device
        # Graphs retain the address of the device-side pointer table. No
        # dummy row can read Host, and real rows require registration first.
        self.pointers = torch.zeros(78, device=device, dtype=torch.long)
        self.main = None
        self.directory = torch.full((runner.capacity // runner.block,), -1,
                                    dtype=torch.long, device=device)
        self.side = torch.zeros(count, dtype=torch.int32, device=device)
        self.hot = torch.empty((0 if self.direct else 78, count, 2, TOP, 576), dtype=torch.uint8, device=device)
        self.tail = torch.zeros((78, count * self.tail_size + pad, 576), dtype=torch.uint8, device=device)
        self.swa = torch.zeros((28, count * self.ring + pad, 576), dtype=torch.uint8, device=device)
        self.previous = torch.full((len(self.keys), count, TOP), -1, dtype=torch.int32, device=device)
        self.reverse = torch.zeros((len(self.keys), count, self.prefix), dtype=torch.int32, device=device)
        self.key_group = {id(p): i for i, p in enumerate(self.keys.values())}
        self.cols = torch.arange(-127, 1, device=device)
        self.full_count = torch.zeros(1, dtype=torch.long, device=device)
        self.matches = torch.zeros(2, dtype=torch.long, device=device)

    def register(self, runner):
        if self.main is not None:
            return
        count = self.count
        nbytes = count * self.stride * 576
        if self.device_history:
            self.main = torch.zeros((78, count, self.stride, 576), dtype=torch.uint8,
                                    device=self.pointers.device)
            self.pointers.copy_(torch.arange(78, device=self.pointers.device) * nbytes + self.main.data_ptr())
            print(f"GLM54 device history rank={runner.rank} owners={count} bytes={self.main.nbytes}", flush=True)
            return
        with coordinated_history(runner):
            shape = (78, count, self.stride, 576)
            if self.hip:
                from .hs_numa import HipHistory
                runner.host = HipHistory(shape)
                print(f"GLM54 mapped HIP history rank={runner.rank} bytes={78*nbytes}", flush=True)
            else:
                runner.host = MappedHostStorage(shape, layer_bytes=nbytes, zero=True, zero_threads=2)
            if runner.host.registered_bytes != 78 * nbytes:
                raise RuntimeError("HiSparse history allocation incomplete")
            if self.lock:
                from .hs_numa import lock_history
                lock_history(runner)
        self.main = runner.host.storage
        if self.hip:
            expected = [runner.host.device_ptr + i * nbytes for i in range(78)]
            self.pointers.copy_(torch.tensor(expected, dtype=torch.long, device="cpu"))
            if self.pointers.tolist() != expected:
                raise RuntimeError("Incomplete HIP history pointer table")
        else:
            bind_history(self.main, self.pointers)
        print(f"GLM54 HiSparse rank={runner.rank} owners={count} host={runner.host.registered_bytes} "
              f"hot={self.hot.nbytes} index={len(self.keys)} RING={self.ring}", flush=True)

    def bind(self, lane, first_block, blocks, block_size):
        # Fake history is read-only, pre-zeroed once and never shared. Rebind
        # every mutable bank, including the independent physical index pages.
        if self.main is None or not 0 <= lane < self.count:
            raise ValueError("Invalid HiSparse lease")
        self.directory[first_block] = lane
        self.previous[:, lane].fill_(-1)
        self.side[lane].zero_()
        self.tail[:, lane * self.tail_size:(lane + 1) * self.tail_size].zero_()
        self.swa[:, lane * self.ring:(lane + 1) * self.ring].zero_()
        for page in self.keys.values():
            page[:len(self.directory) * block_size].view(len(self.directory), -1).index_fill_(0, blocks, 0)

    def begin(self, table, live, pos):
        return SparseWave(self, table, live, pos)


class SparseWave:
    """All indices and ownership decisions are graph-replayed device operations."""
    def __init__(self, store, table, live, pos):
        self.s = store
        key = torch.where(live, table[:, 0], 0).long()
        lane = torch.where(live, store.directory.index_select(0, key), -1)
        self.real = getattr(store, "real", False)
        self.prefix = getattr(store, "prefix", PREFIX)
        self.stride = getattr(store, "stride", STRIDE)
        self.pos = pos
        self.tail_size = getattr(store, "tail_size", TAIL)
        ring = getattr(store, "ring", RING)
        low = 0 if self.real else self.prefix
        torch._assert_async((~live | ((lane >= 0) & (pos >= low) & (pos < self.prefix + self.tail_size))).all(),
                            "Unexpected HiSparse slot or position")
        self.owner = lane.contiguous()
        self.first = (live & (lane != torch.roll(lane, 1))).contiguous()
        self.first[0].copy_(live[0])
        pad = torch.arange(len(pos), device=pos.device)
        tail_live = live & (pos >= self.prefix) if self.real else live
        self.tail = torch.where(tail_live, lane * self.tail_size + pos - self.prefix, store.count * self.tail_size + pad)
        self.window = torch.where(live, lane * ring + pos % ring, store.count * ring + pad)
        self.read = torch.where(live[:, None], lane[:, None] * ring + (pos[:, None] + store.cols) % ring,
                                store.count * ring + pad[:, None])
        if self.real:
            timeline = (pos[:, None] - 127).clamp_min(0) + store.cols + 127
            self.read = torch.where(live[:, None], lane[:, None] * ring + timeline.clamp_max(pos[:, None]) % ring,
                                    store.count * ring + pad[:, None])
        self.matches = {}

    def lookup(self, page, selected):
        s = self.s
        if getattr(s, "direct", False):
            return selected
        group = s.key_group[id(page)]
        old, rev = s.previous[group], s.reverse[group]
        if self.real:
            # Tail slots are mutable on rejection, never eligible for a hit.
            saved = selected.masked_fill(selected >= self.prefix, -1)
        else:
            saved = selected
        match = torch.empty_like(selected, dtype=torch.int32)
        grid = (TOP // 256, len(selected))
        _match[grid](saved, self.owner, old, rev, match, self.prefix, TOP)
        _remember[grid](saved, self.owner, self.first, old, rev, self.prefix, TOP)
        self.matches[id(selected)] = match
        if group == 0:
            s.matches[0].add_((match >= 0).sum())
            valid = (self.owner[:, None] >= 0) & (selected < self.prefix)
            s.matches[1].add_((valid & (selected >= 0)).sum() if self.real else valid.sum())
        return selected

    def gather(self, slot, current, selected):
        s = self.s
        second = 54 <= slot < 82
        bank = slot if slot < 54 else slot - 28
        if second:
            s.swa[slot - 54].index_copy_(0, self.window, current)
        else:
            s.tail[bank].index_copy_(0, self.tail, current)
            if self.real:
                _save_prefix[(len(current),)](s.pointers[bank:bank+1], current, self.owner, self.pos,
                                              current.stride(0), self.stride, self.prefix)
        join = second and not self.real and getattr(s, "fast", False)
        width = TOP + 128 if join else TOP
        output = current.new_empty((len(selected), width, 576))
        if getattr(s, "direct", False):
            from .hs_over import device_read
            device_read(s, self, slot, bank, selected, output, join)
        elif (not self.real and getattr(s, "over", False) and (join or not second)
                and self.prefix == self.stride - 1 and self.tail_size == TAIL):
            from .hs_over import read
            read(s, self, slot, bank, selected, output, join)
        else:
            _read[(width // 4, len(selected))](
                s.pointers[bank:bank+1], s.tail[bank].view(torch.int32),
                s.hot[bank].view(torch.int32), self.owner, self.first, s.side,
                selected, self.matches[id(selected)], output.view(torch.int32),
                self.prefix, self.stride, self.tail_size, TOP, not second,
                s.swa[slot - 54].view(torch.int32) if join else None, self.read if join else None, join)
        if second and not join:
            window = s.swa[slot - 54].index_select(0, self.read.flatten())
            extra = window.view(len(selected), 128, 576)
            output = torch.cat((output, extra), 1)
            if self.real:
                at = self.pos[:, None] + 1 + torch.arange(128, device=current.device)
                output.scatter_(1, at[:, :, None].expand_as(extra), extra)
        return output

    def finish(self):
        if getattr(self.s, "direct", False):
            return
        _flip[(len(self.owner),)](self.owner, self.first, self.s.side)
