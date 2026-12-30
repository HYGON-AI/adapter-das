# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Thin official Worker subclass; runner/loader bodies remain upstream-owned."""

from functools import wraps

from vllm.config import set_current_vllm_config
from vllm.v1.worker.gpu_worker import Worker as OfficialWorker

from hcu_adapter.bridges.vllm_mhc import (
    check_graph_providers, finish_weight_mutation, prepare_weight_mutation,
)
from hcu_adapter.bridges.vllm_model_load import (
    dispatch_model_mutation, dispatch_post_model_load, validate_model_weight_update,
)

from hcu_adapter.features.dsv41.v41_fp8_indexer import check_graph_fp4_provider


def _check_optimized_owners():
    from hcu_adapter.bridges.vllm import (
        extension_reports, require_extension_healthy, require_runtime_healthy,
    )
    from hcu_adapter.extensions import ExtensionStatus

    require_runtime_healthy()
    active = {capability for report in extension_reports()
              if report.status is ExtensionStatus.ACTIVE
              for capability in report.capabilities}
    for capability in ("hcu-v41-fp8-indexer-eager-reference", "dsv41-wo-a-token-major"):
        if capability in active:
            require_extension_healthy(capability)


class Worker(OfficialWorker):
    def init_device(self):
        if self.vllm_config.model_config.enable_sleep_mode:
            from hcu_adapter.bridges.vllm_sleep import install

            install(self.vllm_config)
        from hcu_adapter.bridges.vllm_kv_cache import (
            configure_extensible_allocator, configure_vmm_budget,
        )

        result = super().init_device()
        configure_vmm_budget(self)
        configure_extensible_allocator(self)
        return result

    def extensible_kv_cache_unsupported_reason(self) -> str | None:
        from hcu_adapter.bridges.vllm_kv_cache import vmm_reservation_reason

        return super().extensible_kv_cache_unsupported_reason() or vmm_reservation_reason(self)

    def disable_extensible_kv_cache(self) -> None:
        # The static allocator has its own Core default. Preserve explicit caps.
        implicit = getattr(self, "_hcu_vmm_utilization", None)
        if implicit is not None and self.cache_config.gpu_memory_utilization == implicit:
            self.cache_config.gpu_memory_utilization = None
        super().disable_extensible_kv_cache()

    def _make_model_runner(self):
        from hcu_adapter.bridges.vllm_model_runner import create_model_runner
        from hcu_adapter.features.hy4 import pcp_profile

        if pcp_profile.matches(self.vllm_config):
            pcp_profile.install()

        return create_model_runner(
            self.vllm_config, self.device, default=super()._make_model_runner,
        )

    def initialize_from_config(self, kv_cache_config) -> None:
        from hcu_adapter.bridges.vllm import require_runtime_healthy
        from hcu_adapter.bridges.vllm_kv_cache import localize_kv_cache_config
        from hcu_adapter.bridges.vllm_sampling import reserve_sampling_workspace

        require_runtime_healthy()
        local_config = localize_kv_cache_config(self.vllm_config, kv_cache_config)
        reserve_sampling_workspace(self)
        return super().initialize_from_config(local_config)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with set_current_vllm_config(self.vllm_config):
            _check_optimized_owners()
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = getattr(self.vllm_config, "model_config", None)
        hf = getattr(model, "hf_text_config", None)
        if getattr(hf, "model_type", None) == "deepseek_v4":
            from hcu_adapter.features.dsa import v4_decode_rope

            v4_decode_rope.install()
        with set_current_vllm_config(self.vllm_config):
            _check_optimized_owners()
            dispatch_post_model_load(self, load_dummy_weights=load_dummy_weights)
            from hcu_adapter.bridges.vllm_flashmla_decode import qualify_after_model_load

            qualify_after_model_load(self.vllm_config, self.device)

    def shutdown(self) -> None:
        from hcu_adapter.bridges.vllm_model_runner import release_runner_graphs

        try:
            release_runner_graphs(getattr(self, "model_runner", None))
        finally:
            super().shutdown()

    def _check_graph_dispatch(self) -> None:
        if not self.vllm_config.model_config.enforce_eager:
            check_graph_providers()
            check_graph_fp4_provider()

    def execute_model(self, scheduler_output):
        self._check_graph_dispatch()
        return super().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        self._check_graph_dispatch()
        return super().sample_tokens(grammar_output)

    def execute_dummy_batch(self) -> None:
        self._check_graph_dispatch()
        super().execute_dummy_batch()

    @wraps(OfficialWorker.reload_weights, assigned=("__doc__", "__annotations__"))
    def reload_weights(self, weights_iterator=None, weights_path=None, is_checkpoint_format=True) -> None:
        with set_current_vllm_config(self.vllm_config):
            _check_optimized_owners()
            dispatch_model_mutation(self, operation="reload_weights", role="target")
            validate_model_weight_update(
                self.model_runner.get_model(),
                operation="checkpoint_reload" if is_checkpoint_format else "kernel_reload",
            )
            prepare_weight_mutation(self.vllm_config)
            try:
                return super().reload_weights(weights_iterator, weights_path, is_checkpoint_format)
            finally:
                finish_weight_mutation(self.vllm_config)

    def _start_weight_update(self, is_draft: bool = False) -> None:
        with set_current_vllm_config(self.vllm_config):
            _check_optimized_owners()
            dispatch_model_mutation(
                self, operation="start_weight_update",
                role="draft" if is_draft else "target",
            )
            target = self.get_draft_model() if is_draft else self.model_runner.get_model()
            if target is not None:
                validate_model_weight_update(target, operation="weight_transfer")
            prepare_weight_mutation(self.vllm_config)
            super()._start_weight_update(is_draft=is_draft)
            # Core has selected the target (possibly draft) and set up reload.
            # Keep its bound hook: Core resets engine.model on errors and finish.
            model = getattr(self.weight_transfer_engine, "model", None)
            hook = getattr(model, "_hcu_ple_weight_update", None)
            self._ple_update = hook
            if hook is not None:
                try:
                    hook("start")
                except BaseException:
                    self._abort_ple_update()
                    raise

    def _abort_ple_update(self):
        hook, self._ple_update = self._ple_update, None
        try:
            hook("abort")
        finally:
            # Core ends failed receives/finishes itself. For earlier hook
            # errors, return its KV loan and restore the target and draft head.
            if self._weight_update_active:
                self._end_weight_update(refresh=False)

    def update_weights(self, update_info: dict | list[dict]) -> None:
        try:
            return super().update_weights(update_info)
        except BaseException:
            if getattr(self, "_ple_update", None) is not None:
                self._abort_ple_update()
            raise

    def finish_weight_update(self) -> None:
        with set_current_vllm_config(self.vllm_config):
            hook = getattr(self, "_ple_update", None)
            try:
                if hook is not None:
                    self.weight_transfer_engine.drain_pending()
                    hook("validate")
                super().finish_weight_update()
                if hook is not None:
                    hook("end")
                    self._ple_update = None
            except BaseException:
                if hook is not None:
                    self._abort_ple_update()
                raise
            finally:
                finish_weight_mutation(self.vllm_config)
