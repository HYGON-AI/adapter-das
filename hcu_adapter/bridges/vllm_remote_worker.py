# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Wake an idle remote vLLM 0.36 RPC reader when its parent exits."""

from functools import wraps
import socket
import weakref

from hcu_adapter.infra import hcu_env, post_import


def _enable_remote_wakeup(queue):
    # A local reader already has Core's cancel channel. Never modify the
    # response queue, other MessageQueue users or a provider's instance hooks.
    if (not getattr(queue, "_is_remote_reader", False)
            or getattr(queue, "_spin_condition", True) is not None
            or getattr(queue, "remote_socket", None) is None
            or getattr(queue, "shutting_down", True)
            or "dequeue" in vars(queue) or "shutdown" in vars(queue)
            or not hcu_env.vllm_custom_ops_allowed()):
        return

    import zmq

    # The death-pipe monitor and RPC loop are different threads. Do not
    # close a ZMQ socket from the monitor. EOF on a private socket wakes the
    # reader even if the publisher has already disappeared.
    reader, writer = socket.socketpair()
    weakref.finalize(queue, reader.close)
    close_writer = weakref.finalize(queue, writer.close)
    poller = zmq.Poller()
    poller.register(queue.remote_socket, zmq.POLLIN)
    poller.register(reader, zmq.POLLIN)
    owner = weakref.proxy(queue)
    native = type(queue)

    @wraps(native.shutdown)
    def shutdown():
        try:
            return native.shutdown(owner)
        finally:
            close_writer()

    @wraps(native.dequeue)
    def dequeue(timeout=None, indefinite=False):
        if timeout is None and indefinite:
            if not owner.shutting_down:
                poller.poll()
            if owner.shutting_down:
                raise RuntimeError("cancelled")
        return native.dequeue(owner, timeout=timeout, indefinite=indefinite)

    queue.shutdown = shutdown
    queue.dequeue = dequeue


def _bind(module):
    worker = getattr(module, "WorkerProc", None)
    original = getattr(worker, "monitor_death_pipe", None)
    if original is None or getattr(original, "_hcu_remote_wakeup", False):
        return

    @wraps(original)
    def monitor(self, death_pipe, shutdown_requested):
        if death_pipe is not None:
            _enable_remote_wakeup(self.rpc_broadcast_mq)
        return original(self, death_pipe, shutdown_requested)

    monitor._hcu_remote_wakeup = True
    worker.monitor_death_pipe = monitor


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded("vllm.v1.executor.multiproc_executor", _bind)
