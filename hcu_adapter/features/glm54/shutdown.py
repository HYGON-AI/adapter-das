# SPDX-License-Identifier: Apache-2.0
"""Order vLLM 0.33 output task cleanup for local GLM-5.4 services."""
from contextvars import ContextVar
from functools import cache, wraps
import os

from .ifb_config import DIRECT, IFB_DIRECT


def configure_shutdown():
    # The same setting covers worker exit and ROCm EngineCore cleanup in
    # abort mode. Keep the user's request draining policy and explicit budget.
    os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    _install()


@cache
def _install():
    from vllm.utils.async_utils import run_in_loop
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import BackgroundResources

    # MPClient stops the engines before calling BackgroundResources. Only
    # then is it safe to stop the idle consumer. Cancelling the socket reader
    # first would enqueue EngineDeadError for the still-running consumer.
    closing = ContextVar("glm54_closing", default=None)
    shutdown = AsyncLLM.shutdown
    cleanup = BackgroundResources.__call__

    @wraps(shutdown)
    def stop(self, timeout=None):
        load = getattr(getattr(self, "vllm_config", None), "load_config", None)
        if timeout is None or getattr(load, "load_format", None) not in (DIRECT, IFB_DIRECT):
            return shutdown(self, timeout=timeout)
        token = closing.set(self)
        try:
            return shutdown(self, timeout=timeout)
        finally:
            closing.reset(token)

    @wraps(cleanup)
    def release(self):
        engine = closing.get()
        if (engine is not None and engine.engine_core.resources is self
                and not self.engine_dead and engine.output_handler is not None):
            handler = engine.output_handler

            def cancel_if_idle():
                if not handler.done() and not engine.get_num_unfinished_requests():
                    handler.cancel()

            run_in_loop(handler.get_loop(), cancel_if_idle)
        return cleanup(self)

    AsyncLLM.shutdown = stop
    BackgroundResources.__call__ = release
