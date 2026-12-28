# SPDX-License-Identifier: Apache-2.0
"""Check a Decode DSA graph on one selected gfx938 device, without weights."""
import torch

from hcu_adapter.features.glm54.dp_sparse import select


def main():
    torch.manual_seed(54)
    limit, block = 148480, 16
    pos = torch.tensor([0, 127, 2047, 2048, 4095, 147455, 148479, 3199], device="cuda")
    table = torch.stack([
        torch.randperm(limit // block, device="cuda", dtype=torch.int32) for _ in pos
    ])
    page = torch.randn(limit, 128, dtype=torch.bfloat16, device="cuda")
    query = torch.randn(len(pos), 32, 128, dtype=torch.bfloat16, device="cuda")
    weights = torch.randn(len(pos), 32, device="cuda")
    rows = torch.arange(2048, device="cuda").clamp_max(pos[:, None])
    dense = table.gather(1, rows // block).long() * block + rows % block

    def run():
        return select(query, page, weights, pos, table, block, dense, limit)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        got = run()
    for repeat in range(2):
        if repeat:
            weights.neg_()
        graph.replay()
        for row, last in enumerate(pos.tolist()):
            if last < 2048:
                torch.testing.assert_close(got[row], dense[row])
                continue
            timeline = torch.arange(last + 1, device="cuda")
            ids = table[row, timeline // block].long() * block + timeline % block
            logits = (query[row].float() @ page.index_select(0, ids).float().T).relu_()
            scores = weights[row] @ logits
            want = ids[scores.topk(2048).indices.sort().values]
            torch.testing.assert_close(got[row], want)
        print(f"DSA graph replay {repeat + 1} matched all {len(pos)} rows")


if __name__ == "__main__":
    main()
