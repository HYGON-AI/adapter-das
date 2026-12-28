# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Exercise vLLM worker discovery without a GPU or a vLLM installation."""

from functools import wraps
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call, patch

from hcu_adapter.bridges import vllm_first_device as first
from hcu_adapter.bridges.vllm import detect_hcu
from hcu_adapter.bridges.vllm_first_device import select_first_device


class _Parallel:
    def __init__(self, offset=0, assigned=None):
        self.offset = offset
        self.assigned_physical_gpu_ids = assigned

    def get_local_gpu_index(self, local_rank):
        return local_rank + self.offset


def _runtime(count=4):
    runtime = Mock()
    runtime.device_count.return_value = count
    runtime.is_initialized.return_value = False
    runtime.get_device_properties.return_value = NS(gcnArchName="gfx936")
    return runtime


def _worker(local_rank, parallel):
    return NS(_kwargs={"vllm_config": NS(parallel_config=parallel), "local_rank": local_rank})


# Imported by a real spawn child while it resolves the target. Record both
# discovery during import and the subsequent entry into the worker function.
_EXECUTOR_SOURCE = """
from multiprocessing import current_process
from types import SimpleNamespace as NS
from hcu_adapter.bridges.vllm_first_device import _import_device, select_first_device

bindings = []
runtime = NS(device_count=lambda: 4, is_initialized=lambda: False, set_device=bindings.append)
early = select_first_device(runtime)
class WorkerProc:
    @staticmethod
    def worker_main(pipe, *, vllm_config, local_rank):
        with pipe:
            pipe.send((early, bindings, current_process().name, local_rank, _import_device.get()))
"""


class FirstDeviceTest(unittest.TestCase):
    def test_spawn_resolves_device_before_import(self):
        from importlib.util import module_from_spec, spec_from_file_location

        ctx = mp.get_context("spawn")
        original = ctx.Process
        with TemporaryDirectory() as tmp, patch.object(sys, "path", [tmp, *sys.path]):
            root = Path(tmp)
            for package in ("vllm", "v1", "executor"):
                root /= package
                root.mkdir()
                (root / "__init__.py").touch()
            path = root / "multiproc_executor.py"
            path.write_text(_EXECUTOR_SOURCE, encoding="utf-8")
            spec = spec_from_file_location(first._EXECUTOR, path)
            executor = module_from_spec(spec)
            with patch.dict(sys.modules, {first._EXECUTOR: executor}):
                spec.loader.exec_module(executor)
                mapper = Mock()
                executor.current_platform = NS(logical_device_id_to_visible_device_id=mapper)

                def get_mp_context():
                    return ctx

                get_mp_context.__module__ = "vllm.utils.system_utils"
                executor.get_mp_context = get_mp_context
                with patch("hcu_adapter.infra.registry.replace") as replace:
                    replace.side_effect = lambda obj, name, value, **kw: setattr(obj, name, value)
                    first.install()
                    first.install()
                    replace.assert_called_once()
                scoped = executor.get_mp_context()
                self.assertIs(ctx.Process, original)
                self.assertIsNot(scoped, ctx)
                self.assertIs(scoped.Process(target=print)._target, print)
                for rank, parallel, visible in (
                    (1, _Parallel(), 1),
                    (1, _Parallel(offset=2), 3),
                    (1, _Parallel(assigned=[3, 2]), None),
                    (3, _Parallel(), 1),
                    (1, _Parallel(), 2),
                ):
                    with self.subTest(rank=rank, visible=visible):
                        mapper.reset_mock()
                        mapper.return_value = visible
                        name = f"VllmWorker-{rank}"
                        self._run_worker(scoped, executor, name, parallel, visible)
                        if parallel.assigned_physical_gpu_ids is None:
                            mapper.assert_called_once_with(1 + parallel.offset)
                        else:
                            mapper.assert_not_called()

    def _run_worker(self, ctx, executor, name, parallel, visible):
        reader, writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            name=name, target=executor.WorkerProc.worker_main, args=(writer,),
            kwargs=_worker(1, parallel)._kwargs,
        )
        with reader, writer:
            proc.start()
            writer.close()
            try:
                self.assertTrue(reader.poll(30))
                bindings = [] if visible is None else [visible]
                self.assertEqual(reader.recv(), (visible, bindings, name, 1, None))
            finally:
                proc.join(10)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            self.assertEqual(proc.exitcode, 0)

    def test_non_spawn_and_custom_worker_entry_points_are_unchanged(self):
        def original():
            pass

        original.__module__ = first._EXECUTOR
        original.__qualname__ = "WorkerProc.worker_main"

        @wraps(original)
        def decorated():
            return original()

        mapper = Mock(return_value=1)
        platform = NS(logical_device_id_to_visible_device_id=mapper)
        executor = NS(WorkerProc=NS(worker_main=original), current_platform=platform)
        other = NS(get_start_method=lambda: "fork")
        self.assertIs(first._spawn_context(other, executor), other)
        ctx = mp.get_context("spawn")
        for target in (print, decorated):
            with self.subTest(target=target):
                executor.WorkerProc.worker_main = target
                scoped = first._spawn_context(ctx, executor)
                proc = scoped.Process(target=target, kwargs=_worker(1, _Parallel())._kwargs)
                self.assertIs(proc._target, target)
        mapper.assert_not_called()

    def test_import_hint_is_local_to_one_pid_and_restored_on_failure(self):
        runtime = _runtime()
        token = first._import_device.set((os.getpid() + 1, 2))
        try:
            with patch.object(mp, "current_process", return_value=NS()):
                self.assertIsNone(select_first_device(runtime))
            with patch.dict(sys.modules, {first._EXECUTOR: None}):
                with self.assertRaises(ImportError):
                    first._restore_worker_main(3)
            self.assertEqual(first._import_device.get(), (os.getpid() + 1, 2))
        finally:
            first._import_device.reset(token)
        runtime.set_device.assert_not_called()

    def test_no_binding_from_name_or_inherited_ranks(self):
        env = {"LOCAL_RANK": "1", "RANK": "3", "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "2"}
        runtime = _runtime()
        for name in ("VllmWorker-3", "MainProcess", "EngineCore"):
            with patch.dict(os.environ, env), patch.object(mp, "current_process", return_value=NS(name=name)):
                self.assertIsNone(select_first_device(runtime))
        runtime.set_device.assert_not_called()

    def test_executor_mapping_respects_visible_ordinals(self):
        for count in (1, 2, 4, 6, 8, 16, 32):
            runtime = _runtime(count)
            env = {"HIP_VISIBLE_DEVICES": ",".join(map(str, reversed(range(count))))}
            worker = _worker(count - 1, _Parallel())
            with patch.dict(os.environ, env, clear=True), patch.object(mp, "current_process", return_value=worker):
                detect_hcu(NS(cuda=runtime, version=NS(hip="test")))
                runtime.set_device.assert_called_once_with(count - 1)
                runtime.get_device_properties.assert_called_once_with(count - 1)
                self.assertEqual(dict(os.environ), env)

    def test_repeated_discovery_uses_the_bound_device(self):
        runtime = _runtime()
        runtime.set_device.side_effect = lambda index: setattr(runtime.current_device, "return_value", index)

        def properties(index):
            runtime.is_initialized.return_value = True
            return NS(gcnArchName=("gfx942", "gfx938")[index])

        runtime.get_device_properties.side_effect = properties
        torch = NS(cuda=runtime, version=NS(hip="test"))
        with patch.object(mp, "current_process", return_value=_worker(1, _Parallel())):
            self.assertEqual([detect_hcu(torch).architecture for _ in range(2)], ["gfx938", "gfx938"])
        runtime.set_device.assert_called_once_with(1)
        self.assertEqual(runtime.get_device_properties.call_args_list, [call(1), call(1)])

    def test_initialized_runtime_owns_the_current_device(self):
        runtime = _runtime()
        runtime.is_initialized.return_value = True
        runtime.current_device.side_effect = [3, 2]
        with patch.object(mp, "current_process", return_value=_worker(1, _Parallel())):
            self.assertEqual(select_first_device(runtime), 3)
            self.assertEqual(select_first_device(runtime), 2)
        runtime.set_device.assert_not_called()

    def test_unresolved_or_failed_binding_preserves_detection(self):
        for local, parallel in ((-1, _Parallel()), (True, _Parallel()), (4, _Parallel()),
                                (1, _Parallel(assigned=[3, 2])), (1, None)):
            runtime = _runtime()
            with patch.object(mp, "current_process", return_value=_worker(local, parallel)):
                self.assertIsNone(select_first_device(runtime))
            runtime.set_device.assert_not_called()
        runtime = _runtime()
        runtime.set_device.side_effect = RuntimeError("unavailable")
        with patch.object(mp, "current_process", return_value=_worker(2, _Parallel())):
            self.assertTrue(detect_hcu(NS(cuda=runtime, version=NS(hip="test"))).detected)
            runtime.get_device_properties.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
