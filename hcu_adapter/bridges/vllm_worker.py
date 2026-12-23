# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Thin official Worker subclass; runner/loader bodies remain upstream-owned."""

from contextlib import contextmanager

from vllm.config import set_current_vllm_config
from vllm.v1.worker.gpu_worker import Worker as OfficialWorker

from hcu_adapter.bridges.vllm_mhc import (
    check_graph_providers, finish_weight_mutation, prepare_weight_mutation,
)
from hcu_adapter.bridges.vllm_model_load import dispatch_model_mutation, dispatch_post_model_load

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


@contextmanager
def _transfer_stage(worker):
    stage = worker._m3_update_stage()
    try:
        with stage:
            yield stage
    finally:
        # Core can leave a session active on the peers of a failed receiver.
        # Do not let them receive another chunk or finalize a partial update.
        if worker._m3_update_incomplete and not stage.succeeded:
            worker._m3_transfer_failed = True


class Worker(OfficialWorker):
    # Full reloads can enter M3 even when the startup model was unrelated.
    _m3_coordinate_reloads = False
    # TP and EP membership survives a full load of a different model. A failed
    # return to M3 must not leave only some ranks voting on the next RPC.
    _m3_update_participant = False
    _m3_aiter_loaded = False
    _m3_ep_loaded = False
    _m3_update_incomplete = False
    _m3_transfer_failed = False
    _m3_init_failed = False
    _m3_expert_reload = None

    def _m3_update_stage(self, operation="weight update"):
        from hcu_adapter.bridges import vllm_m3_aiter

        # Ordinary weight RPCs on a non-M3 worker keep their original path.
        # A failed first entry still needs ordered replies until recovery.
        coordinated = self._m3_update_participant or (
            self._m3_coordinate_reloads and self._m3_update_incomplete
        )
        return vllm_m3_aiter.UpdateStage(
            self.vllm_config, enabled=coordinated, operation=operation,
        )

    def _require_m3_ready(self):
        if self._m3_update_incomplete:
            raise RuntimeError(
                "M3 AITER weight update incomplete. Finish the active update "
                "or reload the full model after a failure."
            )

    def init_device(self):
        if self.vllm_config.model_config.enable_sleep_mode:
            from hcu_adapter.bridges.vllm_sleep import install

            install(self.vllm_config)
        return super().init_device()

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

        require_runtime_healthy()
        local_config = localize_kv_cache_config(self.vllm_config, kv_cache_config)
        return super().initialize_from_config(local_config)

    def _discard_m3_transfer(self):
        # Core creates a new engine on full load but its session flags belong
        # to the Worker. Never let the old target or hook survive that swap.
        self._m3_expert_reload = None
        engine = self.weight_transfer_engine
        if getattr(self, "_ple_update", None) is not None:
            self._abort_ple_update()
        elif self._weight_update_active:
            engine.reset_weight_update_target()
        self._weight_update_active = False
        self._weight_update_is_draft = False
        if engine is not None:
            engine.shutdown()
            self.weight_transfer_engine = None

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        # Spawn workers do not inherit the controller's process-local scope.
        from hcu_adapter.bridges import vllm_m3_aiter

        # Startup already fails as a unit. Every subsequent full load, even
        # on a healthy model, must commit on all workers before resuming.
        aiter = vllm_m3_aiter.uses_m3_aiter(self.vllm_config)
        needs_maps = vllm_m3_aiter.requires_ep_maps(self.vllm_config)
        self._m3_update_incomplete = self._m3_coordinate_reloads or aiter
        if self._m3_coordinate_reloads:
            # A failed full load cannot be completed by an old transfer RPC.
            self._m3_transfer_failed = True
            with self._m3_update_stage() as cleanup:
                cleanup.check_reload_policy(aiter, needs_maps)
                if self._m3_update_participant or aiter:
                    self._discard_m3_transfer()
            if not cleanup.succeeded:
                return
        with self._m3_update_stage() as load:
            vllm_m3_aiter.configure(self.vllm_config)
            with set_current_vllm_config(self.vllm_config):
                _check_optimized_owners()
            with vllm_m3_aiter.track_initial_experts(
                self.vllm_config, enabled=aiter and not load_dummy_weights,
            ):
                super().load_model(load_dummy_weights=load_dummy_weights)
            with set_current_vllm_config(self.vllm_config):
                _check_optimized_owners()
                dispatch_post_model_load(self, load_dummy_weights=load_dummy_weights)
                vllm_m3_aiter.validate_loaded_expert_maps(self, expected=needs_maps)
                from hcu_adapter.bridges.vllm_flashmla_decode import qualify_after_model_load

                qualify_after_model_load(self.vllm_config, self.device)
        if load.succeeded:
            self._m3_update_participant = self._m3_update_participant or aiter
            self._m3_coordinate_reloads = (
                self._m3_update_participant or vllm_m3_aiter.can_reload_m3(self.vllm_config)
            )
            self._m3_aiter_loaded = aiter
            self._m3_ep_loaded = needs_maps
            self._m3_update_incomplete = False
            self._m3_transfer_failed = False
            self._m3_init_failed = False

    def save_sharded_state(self, path, pattern=None, max_size=None):
        # Report export failures on the final MP queue so retries see fresh replies.
        with self._m3_update_stage("sharded export"):
            self._require_m3_ready()
            if not self._m3_aiter_loaded:
                return super().save_sharded_state(path, pattern=pattern, max_size=max_size)
            from hcu_adapter.bridges.vllm_m3_aiter import logical_sharded_state

            with logical_sharded_state(self.model_runner.get_model()):
                return super().save_sharded_state(path, pattern=pattern, max_size=max_size)

    def save_tensorized_model(self, tensorizer_config) -> None:
        with self._m3_update_stage("tensorized export"):
            self._require_m3_ready()
            if not self._m3_aiter_loaded:
                return super().save_tensorized_model(tensorizer_config)
            # Tensorizer reloads live W13 directly, without a second conversion.
            # Its meta marker belongs in the file only. Core 0.33 can leave it
            # in state_dict() even on failure, breaking later sharded saves.
            model = self.model_runner.get_model()
            marker = "vllm_tensorized_marker"
            missing = object()
            previous = getattr(model, marker, missing)
            try:
                return super().save_tensorized_model(tensorizer_config)
            finally:
                if getattr(model, marker, missing) is not previous:
                    if previous is missing:
                        delattr(model, marker)
                    else:
                        setattr(model, marker, previous)

    def _check_m3_transfer_engine(self):
        self._check_weight_transfer_engine()
        # Sparse checkpoint patches address the two logical halves of W13.
        # The live AITER parameter already interleaves gate and up rows.
        transfer = getattr(self.vllm_config, "weight_transfer_config", None)
        # An engine can outlive a config change. Check its actual type as
        # well, without importing optional distributed backends on startup.
        backend = getattr(transfer, "backend", None)
        engines = {cls.__name__ for cls in type(self.weight_transfer_engine).__mro__}
        # M2N mixes direct writes with lazy fallback collectives. If a loader
        # fails, neither abandoning nor draining its iterator is safe.
        if backend == "nccl_m2n" or "M2NWeightTransferEngine" in engines:
            raise RuntimeError(
                "M3 AITER does not support nccl_m2n weight transfers. "
                "Use a full checkpoint reload instead."
            )
        if backend == "sparse_nccl" or "SparseNCCLWeightTransferEngine" in engines:
            raise RuntimeError(
                "M3 AITER does not support sparse_nccl updates to interleaved W13. "
                "Use a full checkpoint reload instead."
            )

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        # No rank may enter the trainer rendezvous while a peer still has
        # an incomplete update or lacks the configured transfer engine.
        with self._m3_update_stage("transfer initialization") as preflight:
            self._require_m3_ready()
            if self._m3_aiter_loaded:
                self._check_m3_transfer_engine()
                if self._weight_update_active:
                    raise RuntimeError("Cannot initialize a trainer connection during a weight update")
        if not preflight.succeeded:
            return
        self._m3_init_failed = self._m3_aiter_loaded
        with self._m3_update_stage("transfer initialization") as init:
            super().init_weight_transfer_engine(init_info)
        if init.succeeded:
            self._m3_init_failed = False

    def shutdown_weight_transfer_engine(self) -> None:
        # Core clears the active flag only on the failed receiver. Refuse
        # shutdown on all ranks until full reload retires the old engines.
        with self._m3_update_stage("transfer shutdown"):
            self._require_m3_ready()
            return super().shutdown_weight_transfer_engine()

    def _check_graph_dispatch(self) -> None:
        # A failed RPC can leave this worker alive with partially updated weights.
        self._require_m3_ready()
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

    def _prepare_weight_mutation(self, operation, *, is_draft=False):
        from hcu_adapter.bridges import vllm_m3_aiter

        # Both TP and EP hold interleaved W13. Only EP owns an expert map.
        guarded = self._m3_aiter_loaded
        with self._m3_update_stage() as preflight:
            self._require_m3_ready()
            if not is_draft:
                vllm_m3_aiter.check_ep_config(
                    self.vllm_config, expected=self._m3_ep_loaded, aiter=guarded,
                )
            if guarded and operation == "start_weight_update":
                # Core performs these checks before touching the target. A
                # rejected request must leave the previous model usable.
                self._check_m3_transfer_engine()
                if self._m3_init_failed:
                    raise RuntimeError("M3 AITER transfer initialization failed. Reinitialize the connection.")
                if is_draft and not self.weight_transfer_engine.supports_draft_weight_update:
                    raise RuntimeError(
                        "Weight transfer engine does not support draft model weight updates."
                    )
                if self._weight_update_active:
                    raise RuntimeError(
                        "A weight update is already active. Call finish_weight_update first."
                    )
            _check_optimized_owners()
            dispatch_model_mutation(self, operation=operation, role="draft" if is_draft else "target")
            prepare_weight_mutation(self.vllm_config)
        if preflight.succeeded:
            self._m3_update_incomplete = guarded
        return preflight.succeeded

    def reload_weights(self, *args, **kwargs) -> None:
        from hcu_adapter.bridges import vllm_m3_aiter

        with set_current_vllm_config(self.vllm_config):
            if not self._prepare_weight_mutation("reload_weights"):
                return
            with self._m3_update_stage() as reload:
                try:
                    experts = None
                    checkpoint = args[2] if len(args) > 2 else kwargs.get("is_checkpoint_format", True)
                    if self._m3_aiter_loaded and checkpoint:
                        experts = vllm_m3_aiter.ExpertReload(self.model_runner.get_model())
                    with vllm_m3_aiter.track_expert_reload(experts):
                        result = super().reload_weights(*args, **kwargs)
                    if experts is not None:
                        experts.require_complete()
                finally:
                    finish_weight_mutation(self.vllm_config)
                vllm_m3_aiter.validate_loaded_expert_maps(self)
            if reload.succeeded:
                self._m3_update_incomplete = False
                return result

    def _start_weight_update(self, is_draft: bool = False) -> None:
        from hcu_adapter.bridges import vllm_m3_aiter

        with set_current_vllm_config(self.vllm_config):
            if not self._prepare_weight_mutation("start_weight_update", is_draft=is_draft):
                return
            with _transfer_stage(self):
                super()._start_weight_update(is_draft=is_draft)
                if self._m3_aiter_loaded and not is_draft:
                    self._m3_expert_reload = vllm_m3_aiter.ExpertReload(
                        self.model_runner.get_model(), transfer=True,
                    )
                # Keep the bound hook: Core resets engine.model on errors and finish.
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
            # Core already resets the target on receive errors, but not on
            # errors before finish or while finalizing layerwise reload.
            if self._weight_update_active:
                self._weight_update_active = False
                self.weight_transfer_engine.reset_weight_update_target()
                if self._weight_update_is_draft:
                    from vllm.model_executor.layers.quantization.online.lm_head import (
                        restore_quantized_lm_heads,
                    )
                    if (draft := self.get_draft_model()) is not None:
                        restore_quantized_lm_heads(draft, refresh=False)

    def update_weights(self, update_info: dict | list[dict]) -> None:
        from hcu_adapter.bridges import vllm_m3_aiter

        with _transfer_stage(self):
            if self._m3_transfer_failed:
                self._require_m3_ready()
            try:
                reload = self._m3_expert_reload
                # Draft sessions also broadcast between loader calls, but do
                # not have a target expert tracker. Use Core's active target.
                model = None
                if self._m3_aiter_loaded and self._weight_update_active:
                    model = self.weight_transfer_engine.model
                with vllm_m3_aiter.track_expert_reload(reload, receiving=True, model=model):
                    return super().update_weights(update_info)
            except BaseException:
                if getattr(self, "_ple_update", None) is not None:
                    self._abort_ple_update()
                raise

    def finish_weight_update(self) -> None:
        from hcu_adapter.bridges import vllm_m3_aiter

        with _transfer_stage(self) as finish, set_current_vllm_config(self.vllm_config):
            if self._m3_transfer_failed:
                self._require_m3_ready()
            hook = getattr(self, "_ple_update", None)
            is_draft = getattr(self, "_weight_update_is_draft", False)
            try:
                if hook is not None:
                    self.weight_transfer_engine.drain_pending()
                    hook("validate")
                with vllm_m3_aiter.track_expert_reload(self._m3_expert_reload):
                    super().finish_weight_update()
                if self._m3_expert_reload is not None:
                    self._m3_expert_reload.require_complete()
                    self._m3_expert_reload = None
                if hook is not None:
                    hook("end")
                    self._ple_update = None
            except BaseException:
                if hook is not None:
                    self._abort_ple_update()
                raise
            finally:
                finish_weight_mutation(self.vllm_config)
            if not is_draft:
                vllm_m3_aiter.validate_loaded_expert_maps(self)
        if finish.succeeded:
            self._m3_update_incomplete = False
