"""Exercise two bridge captures replaying concurrently after eager vendor use."""
from types import SimpleNamespace

import torch
from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.plugins import load_general_plugins


@torch.inference_mode()
def main():
    load_general_plugins()
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    from hcu_adapter.bridges.vllm_scaled_mm import install
    from hcu_adapter.kernels.fp8_scaled_mm_cpp import _library
    from vllm.model_executor.kernels.linear.scaled_mm import triton as core

    config = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)
    with set_current_vllm_config(config):
        install()
    dtype = torch.float8_e4m3fn
    w = torch.randn(1024, 1024, device="cuda").to(dtype).T
    sw = torch.rand(1024, 1, device="cuda") * .1 + .001

    def call(x, sx):
        return core.triton_scaled_mm(x, w, sx, sw, torch.bfloat16, None)

    cases = []
    capture_stream = torch.cuda.Stream()
    for rows in (42, 57):
        x = torch.randn(rows, 1024, device="cuda").to(dtype)
        sx = torch.rand(rows, 1, device="cuda") * .1 + .001
        call(x, sx)
        assert _library.cache_info().currsize == 1
        capture_stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            y = call(x, sx)
        cases.append((graph, torch.cuda.Stream(), x, sx, y))

    for _ in range(3):
        for graph, stream, x, sx, _ in cases:
            x.copy_(torch.randn_like(x, dtype=torch.float32).to(dtype))
            sx.uniform_(.001, .1)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph.replay()
        torch.cuda.synchronize()
        for _, _, x, sx, y in cases:
            expected = call(x, sx).float()
            assert float((y.float() - expected).norm() / expected.norm()) <= .005
    print("Triton fallback: concurrent changed-input replays passed", flush=True)


if __name__ == "__main__":
    main()
