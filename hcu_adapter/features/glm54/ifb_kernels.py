# SPDX-License-Identifier: Apache-2.0
"""Keep the DP attention arithmetic of each row inside a mixed layer."""
import torch
from vllm.config import CUDAGraphMode

from hcu_vllm_das.parallel.glm54_decode import flashmla
from hcu_vllm_das.parallel.glm54_parallel import attend
from hcu_vllm_das.parallel.glm54_pcp_ops import expand
from .ifb_config import WINDOW
from .ifb_pages import gather_rows, page_ids, window_ids
from .model import TOP_K, rotary
from .online_kv import prepare_query


class LogicalPage:
    """One request, one layer. The SWA table may have retired old blocks."""
    def __init__(self, bank, table, block):
        self.bank, self.table, self.block = bank, table, block

    def index_select(self, dim, rows):
        physical = self.table[rows // self.block].long() * self.block + rows % self.block
        return self.bank.index_select(0, physical).view(torch.float8_e4m3fn).bfloat16()


def layout(ctx, device, block):
    """Keep every prompt fragment on its prompt path, including singleton tails."""
    if ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL:
        return (), slice(None)
    segments = ctx.additional_kwargs.get("glm54_segments")
    if not segments:
        # V1 profiling and idle DP ranks have no scheduled tokens. Only an
        # explicitly empty slot mapping can justify skipping all attention.
        mappings = getattr(ctx, "slot_mapping", None)
        if not mappings or (next(iter(mappings.values())) >= 0).any().item():
            raise RuntimeError("Missing GLM54 IFB request segments for live rows")
        segments = ()
    prompts, decode = [], []
    cursor = 0
    for seg in segments:
        if seg.prompt:
            # Split only at the model's absolute window boundary, never at
            # cache block edges. A cache hit cannot change a row's arithmetic.
            short = min(seg.prompt, max(0, WINDOW - seg.start))
            if short:
                prompts.append((slice(cursor, cursor + short), seg.start, seg.start % block))
            if short < seg.prompt:
                start = seg.start + short
                prompts.append((slice(cursor + short, cursor + seg.prompt), start, start % block))
        end = cursor + seg.prompt + seg.decode + seg.drafts
        decode.extend(range(cursor + seg.prompt, end))
        cursor = end
    return prompts, torch.tensor(decode, device=device, dtype=torch.long)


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


def prompt_attention(q, cs, w, page, second, first, selected):
    """Use one chronological latent bank per scheduled prompt fragment."""
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

    wk, wv = w["absorbed_kb"]
    content = torch.bmm(q[..., :192].transpose(0, 1), wk).transpose(0, 1)
    query = torch.cat((content, rotary(q[..., 192:], *cs)), dim=-1)
    end = first + len(q)
    timeline = torch.arange(end, device=q.device)
    keys = page.index_select(0, timeline)
    # DSA already supplies causal logical positions with -1 for future rows.
    width = min(TOP_K, (end + 63) // 64 * 64)
    ids = selected[:, :width]
    if second is not None:
        start = max(0, first + 1 - WINDOW)
        extra = second.index_select(0, timeline[start:])
        keys = torch.cat((keys, extra))
        cols = torch.arange(WINDOW, device=q.device)
        window = timeline[first:, None] - (WINDOW - 1) + cols
        offset = (window + end - start).masked_fill(window < start, -1)
        ids = torch.cat((ids, offset), dim=1)
    values, _, _ = flash_mla_sparse_fwd(
        query, keys[:, None, :], ids.int().contiguous()[:, None, :], 1 / 16, 512)
    out = torch.bmm(values.transpose(0, 1), wv)
    return out.transpose(0, 1).reshape(len(q), -1)


def mixed_attention(ctx, q, pos, cs, state, selected, main, src, tail, table):
    block, w = state.block, state.weights
    cache = ctx.additional_kwargs
    if "glm54_parts" not in cache:
        cache["glm54_parts"] = layout(ctx, pos.device, block)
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
    for sl, first, _ in prompts:
        page = LogicalPage(main, src[sl.start], block)
        second = LogicalPage(tail, table[sl.start], block) if tail is not None else None
        angles = tuple(t[sl] for t in cs)
        if first < WINDOW:
            # Preserve the checkpoint's W8A8 KV projection for the initial
            # window. All visible keys fit, including the second-cycle bank.
            rows = torch.arange(first + sl.stop - sl.start, device=q.device)
            history = expand(page.index_select(0, rows), w["kb"])
            extra = expand(second.index_select(0, rows), w["kb"]) if second is not None else None
            qr = torch.cat((q[sl, :, :192], rotary(q[sl, :, 192:], *angles)), -1)
            out[sl] = attend(qr, history, pos[sl], None, extra)
        else:
            out[sl] = prompt_attention(q[sl], angles, w, page, second, first, selected[sl])
    return out
