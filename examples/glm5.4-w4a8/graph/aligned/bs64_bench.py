# SPDX-License-Identifier: Apache-2.0
import os


def create_llm(worker_extension_cls, *, fixed=False):
    from vllm import LLM

    if os.getenv("GLM54_DECODE_LL") != "0" or os.getenv("GLM54_IPC_ONLY") != "1":
        raise RuntimeError("requires RCCL and verified IPC weights")
    return LLM(
        worker_extension_cls=worker_extension_cls,
        model=os.environ["MODEL"],
        trust_remote_code=True,
        dtype="bfloat16",
        enforce_eager=True,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        disable_custom_all_reduce=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        max_model_len=2048 if fixed else 128,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        kv_cache_memory_bytes=2**30 if fixed else 2**27,
        gpu_memory_utilization=0.80,
        load_format="ipc_cache",
        model_loader_extra_config={
            "socket_dir": "/tmp/g54-hipc-static-ipc",
            "mode": "zero_copy",
            "fallback": False,
        },
    )
