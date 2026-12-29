# SPDX-License-Identifier: Apache-2.0
"""Local MTP attention graph. Metadata contents change on every call."""
import torch


class Piece:
    def __init__(self, args):
        self.inputs = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in args)
        self.stream = torch.cuda.Stream()
        self.step = 0
        self.graph = None

    def __call__(self, fn, args, label):
        for a, b in zip(self.inputs, args):
            a.copy_(b)
        if self.step < 2:
            self.step += 1
            parent = torch.cuda.current_stream()
            self.stream.wait_stream(parent)
            with torch.cuda.stream(self.stream):
                out = fn(*self.inputs)
            parent.wait_stream(self.stream)
            for t in out if isinstance(out, tuple) else (out,):
                t.record_stream(parent)
            return out
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            parent = torch.cuda.current_stream()
            self.stream.wait_stream(parent)
            with torch.cuda.stream(self.stream):
                self.graph.capture_begin(capture_error_mode="thread_local")
                self.out = fn(*self.inputs)
                self.graph.capture_end()
            parent.wait_stream(self.stream)
            print(f"GLM54 MTP piece {label}", flush=True)
        self.graph.replay()
        return self.out


def run(state, name, fn, *args, pointers=()):
    if not hasattr(state, "pieces"):
        state.pieces = {}
    key = name, tuple((t.shape, t.dtype, t.device) for t in args), pointers
    if key not in state.pieces:
        state.pieces[key] = Piece(args)
    return state.pieces[key](fn, args, f"{name} m={len(args[0])} rank={state.expert.rank}")


def local(state, x, pos, slots, table, data, body):
    def forward(inp, p, sl, tbl):
        out = torch.empty_like(inp)
        indices = sl.new_empty((len(inp), 2048))
        body(inp, p, sl, tbl, out, indices)
        return out, indices
    if state.index is None:
        state.index = x.new_empty((len(data) + 1, 128))
    return run(state, "attention", forward, x, pos, slots, table,
               pointers=(data.data_ptr(), data.stride(), state.index.data_ptr()))


def local_mlp(state, h, layer, project):
    import torch.distributed as dist
    from hcu_vllm_das.parallel.glm54_decode.moe import local_moe
    expert = state.expert

    def route(x):
        ids, weights = expert.route(x, layer)
        local = (ids - expert.e * expert.rank).int().contiguous()
        return local_moe(x, local, weights, layer["packed"])

    def shared(x):
        return project(project(x, layer["gate_up"]), layer["down"], swiglu=True)

    # Keep RCCL on vLLM's stream and in exactly the original order for
    # padded, active and dummy ranks. Only graph rank-local computation.
    gathered = h.new_empty((8 * len(h), 6144))
    dist.all_gather_into_tensor(gathered, h.contiguous(), group=expert.group)
    partial = run(state, "route", route, gathered)
    routed = partial.new_empty(h.shape)
    work = dist.reduce_scatter_tensor(routed, partial, group=expert.group, async_op=True)
    common = run(state, "shared", shared, h)
    work.wait()
    return (common.float() + routed).bfloat16()
