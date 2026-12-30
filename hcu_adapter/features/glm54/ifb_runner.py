# SPDX-License-Identifier: Apache-2.0
"""Use V1's final request order and prompt boundaries before DP graph selection."""
from typing import NamedTuple

from .ifb_config import IFB_FORMATS


class Segment(NamedTuple):
    start: int
    prompt: int
    decode: int
    drafts: int


def segments(batch, scheduled, drafts):
    result = []
    for i, size in enumerate(scheduled):
        start = int(batch.num_computed_tokens_cpu[i])
        count = int(size)
        verify = len(drafts.get(batch.req_ids[i], ()))
        remaining = max(0, int(batch.num_prompt_tokens[i]) - start)
        prompt = min(count - verify, remaining)
        # Async rejection may still adjust a decode position on the device.
        # The CPU start is only used to address unverified prompt tokens.
        result.append(Segment(start, prompt, count - prompt - verify, verify))
    return tuple(result)


def matches(cfg):
    return (cfg.load_config.load_format in IFB_FORMATS
            and cfg.model_config.hf_config.model_type == "glm_loop")


class IFBRunnerMixin:
    _segments = ()

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        inputs = super()._prepare_inputs(scheduler_output, num_scheduled_tokens)
        self._segments = segments(self.input_batch, num_scheduled_tokens,
                                  scheduler_output.scheduled_spec_decode_tokens)
        return inputs

    def _is_uniform_decode(self, *, force_uniform_decode=None, **kwargs):
        # A four-token prompt tail has exactly the shape of MTP3 verification.
        # Exclude it before DP ranks agree on FULL vs PIECEWISE. Respect the
        # runner's explicit graph capture and dummy-batch overrides.
        if force_uniform_decode is None and any(s.prompt for s in self._segments):
            return False
        return super()._is_uniform_decode(force_uniform_decode=force_uniform_decode, **kwargs)

    def _model_forward(self, *args, **kwargs):
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
        ctx.additional_kwargs["glm54_segments"] = self._segments
        if self.observability_config.cudagraph_metrics:
            print(f"GLM54 IFB step rank={self.parallel_config.data_parallel_rank} "
                  f"mode={ctx.cudagraph_runtime_mode.name} "
                  f"prompt={sum(s.prompt for s in self._segments)} "
                  f"decode={sum(s.decode for s in self._segments)} "
                  f"verify={sum(s.drafts for s in self._segments)}", flush=True)
        return super()._model_forward(*args, **kwargs)


def create_runner(vllm_config, device):
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    if vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL:
        raise ValueError("GLM54 IFB requires PIECEWISE or eager for mixed batches")

    class Runner(IFBRunnerMixin, GPUModelRunner):
        pass

    return Runner(vllm_config, device)


def install():
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory
    register_model_runner_factory("glm54_ifb", matches=matches, create=create_runner)
