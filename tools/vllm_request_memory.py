# SPDX-License-Identifier: Apache-2.0
"""Estimate vLLM 0.36 request tables before loading model weights.

Replace "vllm serve" with "python -m tools.vllm_request_memory" in the
target environment. The estimate covers the default GPU model runner's
token history and MRoPE prefill positions, before KV auto-fit. It excludes
weights, KV, graphs, draft runners, other buffers and allocator overhead.
"""

import json


def estimate(config, *, uva: bool) -> dict[str, int]:
    """Mirror RequestState and RopeState allocation for one local worker."""
    model = config.model_config
    scheduler = config.scheduler_config
    spec = config.speculative_config
    dense = spec is not None and spec.speculator_config.prefer_dense_token_history
    dims = model.mrope_num_dims if model.uses_mrope else 0
    length = model.max_model_len
    seqs = scheduler.max_num_seqs
    if length <= 0 or seqs <= 0 or (model.uses_mrope and dims <= 0):
        raise ValueError("Expected resolved model length, sequence count and RoPE dimensions")

    # Both StagedWriteTensor tables store int32. With UVA disabled both
    # reside on device. A dense history speculator only moves the token IDs.
    table = length * seqs * 4
    host = table * (dims + int(not dense)) if uva else 0
    device = table * (dims + 1) - host
    return {
        "initial_max_model_len": length,
        "max_num_seqs": seqs,
        "max_num_batched_tokens": scheduler.max_num_batched_tokens,
        "mrope_dims": dims,
        "pinned_bytes_per_worker": host,
        "device_bytes_per_worker": device,
    }


def main():
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.common.cli_args import make_arg_parser
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.utils.platform_utils import is_uva_available

    parser = make_arg_parser(FlexibleArgumentParser(description=__doc__))
    args = parser.parse_args()
    if args.model_tag is not None:
        args.model = args.model_tag
    engine = AsyncEngineArgs.from_cli_args(args)
    config = engine.create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER, headless=args.headless
    )
    print(json.dumps(estimate(config, uva=is_uva_available()), sort_keys=True))


if __name__ == "__main__":
    main()
