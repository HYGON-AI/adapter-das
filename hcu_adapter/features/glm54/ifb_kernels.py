# SPDX-License-Identifier: Apache-2.0
"""Keep the DP attention arithmetic of each row inside a mixed layer."""
import torch
from vllm.config import CUDAGraphMode

from hcu_vllm_das.parallel.glm54_decode import flashmla
from .ifb_config import WINDOW
from .ifb_pages import gather_rows, page_ids, window_ids
from .model import TOP_K, rotary
from .native_dp import LocalPrompt, dense_part, prompt_waves
from .online_kv import prepare_query


class LogicalPage:
    """One request, one layer. The SWA table may have retired old blocks."""
    def __init__(self, bank, table, block):
        self.bank, self.table, self.block = bank, table, block

    def index_select(self, dim, rows):
        physical = self.table[rows // self.block].long() * self.block + rows % self.block
        return self.bank.index_select(0, physical).view(torch.float8_e4m3fn).bfloat16()


def layout(ctx, meta, pos, slots, block):
    """Read the ragged schedule once. Uniform graphs never copy lengths to host."""
    if ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return (), slice(None)
    starts = meta.query_start_loc
    info = torch.cat((starts.long(), pos.masked_fill(slots < 0, -1))).tolist()
    starts, ends = info[:len(starts)], info[len(starts):]
    prompts, decode = [], []
    for i, j in zip(starts, starts[1:]):
        if j <= i or i >= len(ends) or ends[i] < 0:
            continue
        j = min(j, len(ends))
        if j - i <= 4 and ends[i] > 0:
            decode.extend(range(i, j))
            continue
        waves = prompt_waves([[(j - i, ends[i] % block)]], block)
        for wave in waves[:2]:
            for _, a, b, offset in wave[0]:
                start = ends[i + a]
                prompts.append((slice(i + a, i + b), start, offset))
        for _, a, b, _ in waves[2][0]:
            decode.extend(range(i + a, i + b))
    return prompts, torch.tensor(decode, device=pos.device, dtype=torch.long)


def schedules(pos):
    main = (pos.int() + 1).clamp_max(TOP_K)
    plans = []
    for lengths in (main, main + main.clamp_max(WINDOW)):
        plans.append([(row, *flashmla.flash_mla.get_mla_decoding_metadata_dense_fp8(row, 64, 1))
                      for row in lengths.split(1)])
    scale = torch.ones(1, dtype=torch.float32, device=pos.device)
    blocks = torch.arange((TOP_K + WINDOW) // 64, device=pos.device, dtype=torch.int32)[None]
    return plans, scale, blocks


def decode_attention(query, cs, w, pos, main, ids, tail, table, block, plan):
    """Each speculative verification row has its own visible length and Q scale."""
    plans, scale, blocks = plan
    wk, wv = w["absorbed_kb"]
    kv = gather_rows(main, ids)
    if tail is not None:
        columns = torch.arange(WINDOW, device=pos.device)
        window = window_ids(table, block, pos, columns)
        start = (pos + 1).clamp_max(TOP_K)[:, None]
        extra = gather_rows(tail, window)
        kv = torch.cat((kv, extra), 1)
        kv.scatter_(1, (start + columns)[:, :, None].expand_as(extra), extra)
    values = []
    # The absorbed-Q kernel has a 16-row tile. This is local arithmetic,
    # never another traversal or another EP collective.
    for start in range(0, len(query), 16):
        part = slice(start, start + 16)
        q8, scales = prepare_query(query[part], wk, tuple(t[part] for t in cs))
        for i in range(len(q8)):
            length, tile, splits = plans[int(tail is not None)][start + i]
            keys = kv[start + i].view(torch.float8_e4m3fn).view(-1, 64, 1, 576)
            args = (q8[i:i+1], keys, blocks[:, :len(keys)], length, 512, tile, splits)
            values.append(flashmla.attend(args, scales[i:i+1], scale))
    y = torch.bmm(torch.cat(values).transpose(0, 1), wv)
    return y.transpose(0, 1).reshape(len(query), -1)


def mixed_attention(ctx, meta, slots, q, pos, cs, state, selected, main, src, tail, table):
    block, w = state.block, state.weights
    cache = ctx.additional_kwargs
    if "glm54_parts" not in cache:
        cache["glm54_parts"] = layout(ctx, meta, pos, slots, block)
    prompts, decode = cache["glm54_parts"]
    out = q.new_zeros((len(q), 64 * 256))
    if isinstance(decode, slice) or len(decode):
        at = pos[decode]
        if "glm54_plan" not in cache:
            cache["glm54_plan"] = schedules(at)
        ids = page_ids(src[decode], block, selected[decode])
        values = decode_attention(q[decode], tuple(t[decode] for t in cs), w, at,
                                  main, ids, tail, table[decode], block, cache["glm54_plan"])
        if isinstance(decode, slice):
            return values
        out.index_copy_(0, decode, values)
    if not prompts:
        return out
    qr = torch.cat((q[..., :192], rotary(q[..., 192:], *cs)), -1)
    for sl, first, offset in prompts:
        page = LogicalPage(main, src[sl.start], block)
        second = LogicalPage(tail, table[sl.start], block) if tail is not None else None
        n = first + sl.stop - sl.start
        read = torch.arange(n, device=q.device)
        if n <= TOP_K:
            out[sl] = dense_part(qr[sl], pos[sl], read, offset, page, second, w)
        else:
            # The local streamed implementation accepts logical indices. Each
            # page view translates them through its own group's block table.
            # LocalPrompt identifies a repeated layer by its execution slot.
            slot = state.slot
            pages = {slot: page} if second is None else {slot - 28: page, slot: second}
            out[sl] = LocalPrompt(pages).attend_part(
                qr[sl], pos[sl], read, max(0, first + 1 - WINDOW), slot,
                w["kb"], selected[sl].clamp_min(0))
    return out
