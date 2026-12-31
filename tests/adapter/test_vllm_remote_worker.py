# SPDX-License-Identifier: Apache-2.0
"""Exercise the headless MP worker's remote RPC reader without an accelerator."""
from concurrent.futures import Future
from multiprocessing import Pipe
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from hcu_adapter.bridges.vllm_remote_worker import _bind, _enable_remote_wakeup


@pytest.mark.parametrize("case", ["local", "native_cancel", "disabled", "unknown", "provider"])
def test_preserve_native_queue(monkeypatch, case):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if case == "disabled" else "1")

    class Queue:
        def dequeue(self, timeout=None, indefinite=False):
            return timeout, indefinite

        def shutdown(self):
            self.shutting_down = True

    queue = Queue()
    queue._is_remote_reader = case != "local"
    queue._spin_condition = object() if case == "native_cancel" else None
    queue.shutting_down = False
    if case != "unknown":
        queue.remote_socket = object()
    if case == "provider":
        queue.dequeue = lambda: "provider"
    original = vars(queue).copy()
    _enable_remote_wakeup(queue)
    assert vars(queue) == original


@pytest.mark.parametrize("via_monitor", [False, True])
def test_remote_rpc_idle_shutdown(monkeypatch, via_monitor):
    zmq = pytest.importorskip("zmq")
    pytest.importorskip("vllm")
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    if via_monitor:
        from vllm.v1.executor.multiproc_executor import WorkerProc

        class TestWorker:
            monitor_death_pipe = WorkerProc.monitor_death_pipe
            worker_response_mq = None

        _bind(SimpleNamespace(WorkerProc=TestWorker))
        shutdown_requested = Event()
    original = MessageQueue.dequeue, MessageQueue.shutdown
    idle, done, polling = Future(), Future(), Event()
    poll = zmq.Poller.poll

    def observe_poll(self, timeout=None):
        if idle.done():
            polling.set()
        return poll(self, timeout)

    monkeypatch.setattr(zmq.Poller, "poll", observe_poll)

    def worker():
        try:
            writer = MessageQueue(n_reader=1, n_local_reader=0, connect_ip="127.0.0.1")
            reader = MessageQueue.create_from_handle(writer.export_handle(), 0)
            writer.wait_until_ready()
            reader.wait_until_ready()
            if via_monitor:
                proc = TestWorker()
                proc.rpc_broadcast_mq = reader
                proc.monitor_death_pipe(child, shutdown_requested)
            else:
                _enable_remote_wakeup(reader)
            assert "dequeue" in vars(reader)
            installed = reader.dequeue, reader.shutdown
            _enable_remote_wakeup(reader)
            assert (reader.dequeue, reader.shutdown) == installed
            assert (MessageQueue.dequeue, MessageQueue.shutdown) == original
            with pytest.raises(TimeoutError):
                reader.dequeue(timeout=0, indefinite=True)
            writer.enqueue((1, "check_health"))
            writer.enqueue((2, "execute_model"))
            assert reader.dequeue(indefinite=True) == (1, "check_health")
            assert reader.dequeue(timeout=2) == (2, "execute_model")
            idle.set_result(reader)
            with pytest.raises(RuntimeError, match="cancelled"):
                reader.dequeue(indefinite=True)
            assert reader.shutting_down
        except BaseException as exc:
            if not idle.done():
                idle.set_exception(exc)
            done.set_exception(exc)
        else:
            done.set_result(None)

    # Keep Core's socket I/O on one thread. Only the monitor calls shutdown.
    # Bound the handshake and the blocking dequeue even on unpatched Core.
    child, parent = Pipe(duplex=False)
    with child, parent:
        Thread(target=worker, daemon=True).start()
        reader = idle.result(timeout=10)
        assert polling.wait(3)
        if via_monitor:
            parent.close()
            assert shutdown_requested.wait(3)
        else:
            reader.shutdown()
        done.result(timeout=3)
        reader.shutdown()  # WorkerProc.finally calls shutdown a second time.
