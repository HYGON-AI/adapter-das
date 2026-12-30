# SPDX-License-Identifier: Apache-2.0
"""One attention call per layer for prefill, decode and MTP verification rows."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from hcu_vllm_das.parallel.glm54_ops import project
from . import dp_sparse
from .hs_profile import LIMITS
from .engine import token_pages
from .ifb_kernels import mixed_attention
from .ifb_pages import causal, gather_rows, page_ids, request_rows
from .model import TOP_K, HIDDEN, index_features, index_key, index_query, rotary
from .online_ops import prompt_mlp


def bank(layer):
    buf = token_pages(layer.kv_cache, layer.ifb.block, True, True)
    # Keep vLLM's physical page stride, including the 64 unused bytes.
    return buf[:, :576]


@triton.jit
def _store(Data, Values, Slots, STRIDE: tl.constexpr):
    i = tl.program_id(0)
    slot = tl.load(Slots + i)
    if slot >= 0:
        col = tl.arange(0, 1024)
        value = tl.load(Values + i * 576 + col, col < 576, 0)
        tl.store(Data + slot.to(tl.int64) * STRIDE + col, value, col < 576)


def draft_attention(query, main, ids):
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

    # Cap temporary BF16 storage independently of the scheduler token budget.
    chunk = max(1, 32768 // ids.size(1))
    outputs = []
    for start in range(0, len(query), chunk):
        part = slice(start, start + chunk)
        rows = ids[part]
        data = gather_rows(main, rows)
        idx = torch.arange(rows.numel(), device=rows.device, dtype=torch.int32)
        idx = idx.view_as(rows).masked_fill(rows < 0, -1)
        values = data.view(torch.float8_e4m3fn).bfloat16().view(-1, 1, 576)
        result, _, _ = flash_mla_sparse_fwd(
            query[part].contiguous(), values, idx[:, None], 1 / 16, 512)
        outputs.append(result)
    return torch.cat(outputs)


def attention(x: torch.Tensor, positions: torch.Tensor, selected: torch.Tensor,
              name: str, output: torch.Tensor, indices: torch.Tensor | None) -> None:
    ctx = get_forward_context()
    layer = ctx.no_compile_layers[name]
    state = layer.ifb
    if ctx.attn_metadata is None:
        output.zero_()
        if indices is not None:
            indices.fill_(-1)
        return
    meta = ctx.attn_metadata[name]
    slots = ctx.slot_mapping[name][:len(x)].long()
    if len(slots) < len(x):
        slots = F.pad(slots, (0, len(x) - len(slots)), value=-1)
    live = slots >= 0
    pos = torch.where(live, positions, 0).long()
    row = request_rows(meta.query_start_loc, slots)
    table = meta.block_table.index_select(0, row).masked_fill(~live[:, None], 0)
    data = bank(layer)
    upper = state.limit if ctx.cudagraph_runtime_mode == CUDAGraphMode.FULL else meta.max_seq_len
    if (name.startswith("draft.") and getattr(state, "pieces_on", False)
            and state.source == name and len(x) in _DRAFT_ROWS and state.limit in LIMITS
            and state.limit - 1024 <= upper <= state.limit and table.size(1) >= state.limit // 16
            and indices is not None and not torch.cuda.is_current_stream_capturing()):
        from .hs_draft import local

        def body(inp, p, sl, tbl, out, idx):
            _compute(inp, p, sl, tbl, data, state, name, out, idx, idx, state.limit, None, None)
        y, ids = local(state, x, pos, slots, table, data, body)
        output.copy_(y)
        indices.copy_(ids)
        return
    _compute(x, pos, slots, table, data, state, name, output, indices, selected, upper, ctx, row)


def _compute(x, pos, slots, table, data, state, name, output, indices, selected, upper, ctx, row):
    live = slots >= 0
    w = state.weights
    project_fn = project
    if getattr(state, "fast", False) and name.startswith("draft."):
        from .hs_fast import draft_project
        project_fn = draft_project
    a = F.rms_norm(x, (HIDDEN,), w["pre"], 1e-5)
    qa, kv = project_fn(a, w["qkv"]).split((2048, 576), -1)
    qr = F.rms_norm(qa, (2048,), w["qnorm"], 1e-5)
    angle = pos.float()[:, None, None] * state.inv
    cs = angle.cos().bfloat16(), angle.sin().bfloat16()
    latent = F.rms_norm(kv[:, :512], (512,), w["knorm"], 1e-5)
    keys = torch.cat((latent, rotary(kv[:, None, 512:], *cs).squeeze(1)), -1)
    keys = keys.masked_fill(~live[:, None], 0)
    torch._assert_async(keys.abs().amax() <= 448, "GLM54 IFB KV exceeds E4M3 range")
    encoded = keys.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    _store[(len(x),)](data, encoded, slots.contiguous(), data.stride(0))
    tail = None
    main, source_table = data, table
    if state.source != name:
        main = bank(ctx.no_compile_layers[state.source])
        source_meta = ctx.attn_metadata[state.source]
        source_table = source_meta.block_table.index_select(0, row).masked_fill(~live[:, None], 0)
        tail = data
    elif "index" in w:
        ix = w["index"]
        if state.index is None:
            state.index = x.new_empty((len(data) + 1, 128))
        write = torch.where(live, slots, len(data))
        features = index_features
        if getattr(state, "radix", False) and name.startswith("draft."):
            from .hs_index import fused_features
            features = fused_features
        state.index.index_copy_(0, write, index_key(a, cs, ix, features, project))
        rows = causal(pos, TOP_K)
        if upper > TOP_K:
            q, weights = index_query(a, qr, cs, ix, features, project_fn)
            rows = dp_sparse.select(q, state.index, weights, pos, table,
                                    state.block, rows, min(upper, state.limit), logical=True,
                                    radix=getattr(state, "radix", False))
        indices.copy_(rows)
        selected = indices
    q = project_fn(qr, w["qb"]).view(-1, 64, 256)
    if not name.startswith("draft."):
        out = mixed_attention(ctx, q, pos, cs, state, selected, main,
                              source_table, tail, table)
        torch.add(x, project(out, w["out"]), out=output)
        if len(x) >= 64:
            output.masked_fill_(~live[:, None], 0)
        return
    wk, wv = w["absorbed_kb"]
    count = min(TOP_K, max(64, ((upper + 63) // 64) * 64))
    content = torch.bmm(q[..., :192].transpose(0, 1), wk).transpose(0, 1)
    query = torch.cat((content, rotary(q[..., 192:], *cs)), dim=-1)
    ids = page_ids(source_table, state.block, selected[:, :count])
    out = draft_attention(query, main, ids)
    out = torch.bmm(out.transpose(0, 1), wv).transpose(0, 1).reshape(len(x), -1)
    output_fn = project
    if getattr(state, "pieces_on", False):
        from .hs_words import bounded_project as output_fn
    torch.add(x, output_fn(out, w["out"]), out=output)


_DRAFT_ROWS = tuple(range(1, 17)) + tuple(range(20, 65, 4))


def experts(x: torch.Tensor, name: str) -> torch.Tensor:
    ctx = get_forward_context()
    state = ctx.no_compile_layers[name].ifb
    w = state.weights
    h = F.rms_norm(x, (HIDDEN,), w["post"], 1.e-5)
    if "packed" not in w:
        return x + project(project(h, w["gate_up"]), w["down"], swiglu=True)
    # vLLM pads all ranks to the same bucket during replay. In eager
    # execution even a rank with no requests must join both collectives.
    dp = ctx.dp_metadata
    width = len(h) if dp is None else int(dp.num_tokens_across_dp_cpu.max())
    padded = F.pad(h, (0, 0, 0, width - len(h)))
    expert_project = project
    if getattr(state, "expert_graph", False):
        from .hs_words import bounded_project as expert_project
    if (getattr(state, "expert_graph", False) and width in _DRAFT_ROWS
            and not torch.cuda.is_current_stream_capturing()):
        from .hs_draft import local_mlp
        y = local_mlp(state, padded, w, expert_project)
    else:
        y = prompt_mlp(state.expert, padded, w, 8 * width, expert_project,
                       skip_zero=width >= 64, ordered=state.slot is not None)
    return x + y[:len(x)]


# The enclosing graph must own these buffers. Returning fresh allocations
# from an uncaptured op would leave the next replay with stale pointers.
direct_register_custom_op("glm54_ifb_attention", attention,
                          mutates_args=["output", "indices"],
                          fake_impl=lambda *args, **kwargs: None)
direct_register_custom_op("glm54_ifb_experts", experts,
                          fake_impl=lambda x, name: torch.empty_like(x))
