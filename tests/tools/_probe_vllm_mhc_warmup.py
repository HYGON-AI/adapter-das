# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise v0.36 mHC warmup and replay on a target without packed BF16."""

import torch


@torch.inference_mode()
def main():
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin
    from hcu_adapter.bridges import vllm_mhc
    from hcu_adapter.infra import hcu_env
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    torch.cuda.set_device(0)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
    assert arch in ('gfx928', 'gfx936')
    hcu_runtime_plugin()
    from vllm.model_executor.layers.mhc import MHCPreOp, MHCPostOp, MHCFusedPostPreOp
    from vllm.model_executor.kernels.mhc import tilelang_kernels as tl
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch, mhc_post_torch

    cfg = VllmConfig()
    assert cfg.kernel_config.enable_jit_warmup
    if hcu_env.vllm_custom_ops_allowed():
        assert vllm_mhc.selected_mode() == 'torch'
    else:
        from vllm.model_executor.layers.mhc import HAS_TILELANG_MHC

        assert vllm_mhc.selected_mode() == 'stock' and not HAS_TILELANG_MHC
    vllm_mhc.require_healthy()
    with set_current_vllm_config(cfg):
        pre, post, fuse = MHCPreOp(), MHCPostOp(), MHCFusedPostPreOp()
        registry = JitWarmupRegistry(cfg)
        shape = dict(hidden_size=4096, hc_mult=4)
        with registry.activate():
            tl._MHC_PRE_BIG_FUSE_TILELANG_KERNEL.register_warmup(
                cfg, **shape, use_norm_weight=True, rms_eps=1e-6, hc_pre_eps=1e-6,
                hc_sinkhorn_eps=1e-6, hc_post_mult_value=2.0, sinkhorn_repeat=20,
                norm_eps=(1e-6, 1e-6))
            tl._MHC_POST_TILELANG_KERNEL.register_warmup(**shape)
            tl._MHC_FUSED_TILELANG_KERNEL.register_warmup(cfg, **shape)
            tl._HC_PRENORM_GEMM_TILELANG_KERNEL.register_warmup(cfg, **shape, n_out=24)
        registry.warmup()
        assert len(registry) == 0, 'inactive mHC implementation entered the JIT queue'

        torch.manual_seed(122)
        for tokens in (1, 17, 128):
            residual = torch.randn(tokens, 4, 4096, dtype=torch.bfloat16, device='cuda')
            x = torch.randn(tokens, 4096, dtype=torch.bfloat16, device='cuda')
            norm = torch.randn(4096, dtype=torch.bfloat16, device='cuda')
            fn = torch.randn(24, 16384, device='cuda') * .001
            args = (fn, torch.randn(3, device='cuda'), torch.randn(24, device='cuda'),
                    1e-6, 1e-6, 1e-6, 2.0, 20)

            def execute():
                a, b, y = pre(residual, *args, norm_weight=norm, norm_eps=1e-6)
                return (post(x, residual, a, b), y,
                        *fuse(x, residual, a, b, *args, norm_weight=norm, norm_eps=1e-6))

            def rms(h):
                return (h.float() * torch.rsqrt(h.float().square().mean(-1, True) + 1e-6)).to(norm.dtype) * norm

            def check(out):
                a, b, y = mhc_pre_torch(residual, *args)
                r = mhc_post_torch(x, residual, a, b)
                a, b, z = mhc_pre_torch(r, *args)
                torch.testing.assert_close(out, (r, rms(y), r, a, b, rms(z)), rtol=.02, atol=.02)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    out = execute()
            torch.cuda.current_stream().wait_stream(stream)
            check(out)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = execute()
            for change in (.25, -.5):
                old = out[0].clone()
                x.add_(change)
                graph.replay()
                check(out)
                assert not torch.equal(out[0], old)
            print(f'{tokens} tokens: pre, post, fused and two changed-input replays passed')


if __name__ == '__main__':
    main()
