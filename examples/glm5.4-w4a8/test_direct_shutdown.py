# SPDX-License-Identifier: Apache-2.0
"""Exercise vLLM 0.33's threaded shutdown with an idle output consumer."""
import asyncio
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import zmq.asyncio

from hcu_adapter.features.glm54.shutdown import configure_shutdown


def test_worker_cleanup_budget(monkeypatch):
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    monkeypatch.delenv(key, raising=False)
    configure_shutdown()
    assert os.environ[key] == "60"
    monkeypatch.setenv(key, "90")
    configure_shutdown()
    assert os.environ[key] == "90"


@pytest.mark.parametrize("fmt,pending,dead,timeout,expected", [
    ("glm54_direct", 0, False, 0, "cancel"),
    ("glm54_ifb_direct", 0, False, 30, "cancel"),
    ("glm54_direct", 1, False, 0, "error"),
    ("glm54_ifb_direct", 0, True, 0, "error"),
    ("glm54_direct", 0, False, None, "error"),
    ("glm54_ipc", 0, False, 0, "error"),
    ("auto", 0, False, 0, "error"),
])
def test_output_shutdown_order(monkeypatch, fmt, pending, dead, timeout, expected):
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import BackgroundResources
    from vllm.v1.engine.exceptions import EngineDeadError

    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "60")
    configure_shutdown()

    async def exercise():
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        events = []

        async def reader():
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # vLLM AsyncMPClient forwards socket task cancellation this way.
                queue.put_nowait(EngineDeadError())

        async def consumer():
            try:
                assert isinstance(await queue.get(), EngineDeadError)
                events.append("error")
            except asyncio.CancelledError:
                events.append("cancel")

        async def settled():
            await asyncio.gather(resources.output_queue_task, handler)

        with zmq.asyncio.Context() as ctx:
            resources = BackgroundResources(ctx=ctx, output_socket=ctx.socket(zmq.PULL),
                                            output_queue_task=asyncio.create_task(reader()),
                                            engine_dead=dead)
            handler = asyncio.create_task(consumer())
            await asyncio.sleep(0)

            def stop_core(timeout):
                assert not handler.done()
                resources()
                # Force the event loop to process socket closure before
                # AsyncLLM.shutdown can cancel the handler itself.
                asyncio.run_coroutine_threadsafe(settled(), loop).result(timeout=5)

            engine = NS(vllm_config=NS(load_config=NS(load_format=fmt)),
                        engine_core=NS(resources=resources, shutdown=stop_core),
                        get_num_unfinished_requests=lambda: pending, output_handler=handler)
            with patch("vllm.v1.engine.async_llm.shutdown_prometheus"):
                await asyncio.to_thread(AsyncLLM.shutdown, engine, timeout=timeout)
            assert events == [expected]

    asyncio.run(exercise())
