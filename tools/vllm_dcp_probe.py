# SPDX-License-Identifier: Apache-2.0
"""Verify causal MTP rows through Core's BF16 Triton MLA and DCP reduction."""
from types import SimpleNamespace


def causal_mtp(group, rank):
    import torch
    import torch.distributed as dist
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonDecodeMetadata, MLACommonMetadata,
    )
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl
    from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs

    from hcu_adapter.bridges.vllm_dcp_mtp import _verification_rows

    # Use the existing two-rank device group without creating a model engine.
    def gather(x, dim):
        assert dim == 0
        out = x.new_empty((2 * len(x), *x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out

    def scatter(x, dim):
        assert dim == 1
        x = x.transpose(0, 1).contiguous()
        out = x.new_empty((len(x) // 2, *x.shape[1:]))
        dist.reduce_scatter_tensor(out, x, group=group)
        return out.transpose(0, 1)

    cp = SimpleNamespace(world_size=2, rank_in_group=rank, all_gather=gather,
                         reduce_scatter=scatter)
    impl = TritonMLAImpl.__new__(TritonMLAImpl)
    impl.kv_lora_rank, impl.dcp_world_size = 512, 2
    impl.decode_sliding_window, impl.scale, impl._sm_count = None, 1.0, 1
    layer = SimpleNamespace(_k_scale=torch.ones(1, device="cuda"))
    # Three requests, including a page crossing and an initially empty rank.
    widths = [4, 2, 1]
    bounds = [11, 33, 1]
    starts = torch.tensor([0, 4, 6, 7], device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 5], [4, 1], [3, 0]], device="cuda", dtype=torch.int32)
    query = torch.zeros((7, 16, 576), device="cuda", dtype=torch.bfloat16)
    cache = query.new_zeros(6, 16, 576)
    # Q=0 makes the exact causal answer the mean of visible values. Only
    # changing token 9 must affect rows 2 and 3 at length 11, only row 3
    # at length 10, and no rows after two or three rejected drafts.
    slots = torch.arange(7, device="cuda")
    for request, n in enumerate(bounds):
        pos = torch.arange(rank, n, 2, device="cuda")
        cache[table[request, pos // 32], pos // 2 % 16, 1] = request + 1
    errors = {}
    for sentinel in (0, 16):
        if rank == 1:
            cache[2, 4, 0] = sentinel
        expected = torch.zeros((7, 8, 512), dtype=torch.float32, device="cuda")
        expected[:, :, 1] = torch.tensor([1, 1, 1, 1, 2, 2, 3], device="cuda")[:, None]
        for rejected in range(4):
            lengths = [bounds[0] - rejected, *bounds[1:]]
            visible = [n - w + t + 1 for n, w in zip(lengths, widths) for t in range(w)]
            totals = torch.tensor(lengths, device="cuda", dtype=torch.int32)
            expected[:4, :, 0] = torch.tensor(
                [sentinel / n if n > 9 else 0 for n in visible[:4]], device="cuda")[:, None]
            metadata = MLACommonMetadata(
                num_reqs=3, max_query_len=4, max_seq_len=max(bounds),
                num_actual_tokens=7, query_start_loc=starts, slot_mapping=slots,
                num_decodes=3, num_decode_tokens=7, num_prefills=0,
                decode=MLACommonDecodeMetadata(table, (totals + 1 - rank) // 2, totals),
            )
            rows = _verification_rows(metadata, 2, rank, 1)
            out, lse = impl.forward_mqa(query, cache, rows, layer)
            reduced, logsum = cp_lse_ag_out_rs(
                out, lse, cp, return_lse=True, seq_lens=rows.decode.seq_lens,
                query_start_loc=rows.query_start_loc,
            )
            reference = torch.tensor(visible, device="cuda").float().log()[:, None]
            torch.testing.assert_close(logsum, reference.expand_as(logsum), atol=1e-5, rtol=0)
            torch.testing.assert_close(reduced.float(), expected, atol=0, rtol=0.01)
            errors[f"{sentinel}-{rejected}"] = (reduced.float() - expected).abs().max().item()
    return errors
