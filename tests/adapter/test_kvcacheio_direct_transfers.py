# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The direct transfers against the reference of upstream's kernels.

The host's "direct" io backend hands indices that live on the host and moves
whole pages between a device pool and a host pool (sglang/srt/mem_cache/
l2_transfer.py: "The direct backend supplies CPU indices even for a CUDA
pool"). The reference below is the one of upstream's kernels
(kernels/aot/tests/test_kvcacheio.py, ref_copy_with_indices*). SGLang 1.0.0
runs the GLM-5.3-Flash recipe on this backend with a page_first_direct host
layout; on HCU every scheduler died in the first write-through on 2026-12-19
("Expected all tensors to be on the same device, but got index is on cpu").
"""

import pytest
import torch

from sgl_kernel import kvcacheio as K

PAGE = 4
PAGES, LAYERS, ROW = 7, 3, (1, 5)  # the MLA host pool's page: (page_size, 1, kv_cache_dim)


def page_run(page_size, pages):
    """Token-slot ids of whole pages, as the controller hands them: page_size consecutive ids per page."""
    offsets = torch.arange(page_size, dtype=torch.int32)
    return torch.cat([page * page_size + offsets for page in pages])


def host_pool(page_size=PAGE):
    """A page_first_direct host buffer: (num_pages, num_layers, page_size, 1, kv_cache_dim)."""
    return torch.zeros(PAGES, LAYERS, page_size, *ROW, dtype=torch.float32)


def device_layers(page_size=PAGE, two_dimensional=False):
    shape = (PAGES * page_size, *ROW) if not two_dimensional else (PAGES * page_size, ROW[-1])
    return [torch.randn(*shape, dtype=torch.float32) for _ in range(LAYERS)]


def reference_lf_pf(src_layers, dst, src_indices, dst_indices, page_size):
    """Upstream's reference: every page_size ids name one page, moved as a block, layer by layer."""
    for layer, src in enumerate(src_layers):
        for i in range(0, len(src_indices), page_size):
            page = dst[dst_indices[i] // page_size][layer]
            page[...] = src[src_indices[i : i + page_size]].to(page.device).reshape(page.shape)


def reference_pf_lf(src, dst, src_indices, dst_indices, layer_id, page_size):
    for i in range(0, len(src_indices), page_size):
        dst[dst_indices[i : i + page_size]] = src[src_indices[i] // page_size][layer_id].to(
            dst.device
        )


@pytest.mark.parametrize("two_dimensional", [False, True])
def test_all_layer_lf_pf_moves_whole_pages_of_every_layer(two_dimensional):
    src = device_layers(two_dimensional=two_dimensional)
    dst = host_pool()
    want = dst.clone()
    src_ids, dst_ids = page_run(PAGE, [5, 1]), page_run(PAGE, [0, 3])
    reference_lf_pf(src, want, src_ids, dst_ids, PAGE)

    K.transfer_kv_all_layer_direct_lf_pf(src, [dst], src_ids, dst_ids, PAGE)

    torch.testing.assert_close(dst, want)
    assert dst.dtype == torch.float32 and dst.shape == (PAGES, LAYERS, PAGE, *ROW)


def test_all_layer_lf_pf_leaves_the_other_pages_alone():
    src = device_layers()
    dst = host_pool()
    K.transfer_kv_all_layer_direct_lf_pf(src, [dst], page_run(PAGE, [6]), page_run(PAGE, [2]), PAGE)
    untouched = [page for page in range(PAGES) if page != 2]
    assert all(dst[page].abs().sum() == 0 for page in untouched)
    torch.testing.assert_close(dst[2], torch.stack([layer[6 * PAGE : 7 * PAGE].reshape(PAGE, *ROW) for layer in src], dim=0))


def test_per_layer_pf_lf_brings_pages_back_to_their_device_rows():
    src = host_pool().normal_()
    src_ids, dst_ids = page_run(PAGE, [2, 4]), page_run(PAGE, [1, 5])
    for layer in range(LAYERS):
        dst = torch.zeros(PAGES * PAGE, *ROW)
        want = dst.clone()
        reference_pf_lf(src, want, src_ids, dst_ids, layer, PAGE)

        K.transfer_kv_per_layer_direct_pf_lf([src], [dst], src_ids, dst_ids, layer, PAGE)

        torch.testing.assert_close(dst, want)


def test_per_layer_pf_lf_reshapes_a_page_to_two_dimensional_rows():
    src = host_pool().normal_()
    dst = torch.zeros(PAGES * PAGE, ROW[-1])
    want = dst.clone()
    src_ids, dst_ids = page_run(PAGE, [0]), page_run(PAGE, [3])
    for i in range(0, len(src_ids), PAGE):
        want[dst_ids[i : i + PAGE]] = src[src_ids[i] // PAGE][1].to(dst.device).reshape(PAGE, ROW[-1])

    K.transfer_kv_per_layer_direct_pf_lf([src], [dst], src_ids, dst_ids, 1, PAGE)

    torch.testing.assert_close(dst, want)


def test_page_size_one_is_one_row_per_page():
    src = device_layers(page_size=1)
    dst = host_pool(page_size=1)
    want = dst.clone()
    src_ids = torch.tensor([6, 2, 4], dtype=torch.int32)
    dst_ids = torch.tensor([4, 0, 3], dtype=torch.int32)
    reference_lf_pf(src, want, src_ids, dst_ids, 1)

    K.transfer_kv_all_layer_direct_lf_pf(src, [dst], src_ids, dst_ids, 1)

    torch.testing.assert_close(dst, want)


def test_direct_is_row_by_row_with_int32_ids():
    """Layer-first on both sides: upstream's ref_copy_with_indices."""
    src = torch.randn(PAGES * PAGE, *ROW)
    dst = torch.full((PAGES * PAGE, *ROW), 7.0)
    src_ids = torch.tensor([26, 3, 3, 0], dtype=torch.int32)
    dst_ids = torch.tensor([1, 27, 5, 7], dtype=torch.int32)
    want = dst.clone()
    want[dst_ids.long()] = src[src_ids.long()]

    K.transfer_kv_direct([src], [dst], src_ids, dst_ids, PAGE)

    torch.testing.assert_close(dst, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card: the rows are on the device, the ids on the host")
def test_host_ids_with_device_rows():
    """What the scheduler hands the direct backend: device rows, a pinned host pool, ids on the host."""
    src = [layer.cuda() for layer in device_layers()]
    dst = host_pool().pin_memory()
    want = dst.cpu()
    src_ids, dst_ids = page_run(PAGE, [5, 1]), page_run(PAGE, [0, 3])
    reference_lf_pf(src, want, src_ids, dst_ids, PAGE)

    K.transfer_kv_all_layer_direct_lf_pf(src, [dst], src_ids, dst_ids, PAGE)
    torch.cuda.synchronize()

    torch.testing.assert_close(dst.cpu(), want)

    back = torch.zeros(PAGES * PAGE, *ROW, device="cuda")
    want_back = back.cpu()
    host_ids, device_ids = page_run(PAGE, [3, 0]), page_run(PAGE, [6, 2])
    reference_pf_lf(dst, want_back, host_ids, device_ids, LAYERS - 1, PAGE)

    K.transfer_kv_per_layer_direct_pf_lf([dst], [back], host_ids, device_ids, LAYERS - 1, PAGE)
    torch.cuda.synchronize()

    torch.testing.assert_close(back.cpu(), want_back)

    rows = torch.randn(PAGES * PAGE, *ROW).cuda()
    got = torch.full((PAGES * PAGE, *ROW), 7.0, device="cuda")
    K.transfer_kv_direct([rows], [got], src_ids, dst_ids, PAGE)
    torch.cuda.synchronize()

    want = got.cpu().clone()
    want[dst_ids.long().cpu()] = rows.cpu()[src_ids.long().cpu()]
    torch.testing.assert_close(got.cpu(), want)
