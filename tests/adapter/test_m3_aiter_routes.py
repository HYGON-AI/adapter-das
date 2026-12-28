# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from threading import Barrier, local
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    source = Path(__file__).resolve().parents[2] / "hcu_adapter/bridges/vllm_m3_aiter.py"
    specification = importlib.util.spec_from_file_location("m3_routes_under_test", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    calls = []
    vendor = ModuleType("aiter.moe")
    vendor.get_aiter_moe_config = lambda *args, **kwargs: (
        True, SimpleNamespace(solution_type="triton", need_shuffle=False)
    )

    def execute(hidden, first, second, weights, routes, configuration, **kwargs):
        for row in routes:
            assert row.unique().numel() == row.numel()
        mapping = kwargs["expert_map"]
        assert mapping.numel() == kwargs["global_num_experts"]
        assert mapping[:first.shape[0]].tolist() == list(range(first.shape[0]))
        assert (mapping[first.shape[0]:] == -1).all()
        assert (weights[mapping[routes.long()] < 0] == 0).all()
        calls.append((hidden, weights, routes, mapping))
        return hidden.clone()

    vendor.aiter_moe = execute
    monkeypatch.setitem(sys.modules, "aiter.moe", vendor)

    def register(*args, **kwargs):
        def decorate(function):
            function.register_fake = lambda fake: fake
            return function
        return decorate

    monkeypatch.setattr(torch.library, "custom_op", register)
    module.prepare()
    return module, calls


@pytest.mark.parametrize("sentinel", [False, True])
def test_nonlocal_routes_do_not_collide_with_live_local_zero(bridge, sentinel):
    module, calls = bridge
    mapping = torch.tensor([-1, 0, -1, 1] + ([-1] if sentinel else []))
    routes = torch.tensor([[1, 0, 3, -1]], dtype=torch.int32)
    original = routes.clone()
    hidden = torch.ones(1, 4)
    first = torch.ones(2, 8, 4)
    second = torch.ones(2, 4, 4)
    module._OP(hidden, first, second, torch.ones(1, 4), routes, mapping, 4)
    _, weights, normalized, _ = calls[0]
    assert normalized.tolist() == [[0, 3, 1, 5]]
    assert weights.tolist() == [[1.0, 0.0, 1.0, 0.0]]
    assert torch.equal(routes, original)


def test_all_nonlocal_routes_have_distinct_masked_ids_and_zero_input(bridge):
    module, calls = bridge
    module._OP(
        torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
        torch.ones(1, 2), torch.tensor([[0, 2]], dtype=torch.int32),
        torch.tensor([-1, 0, -1, 1]), 4,
    )
    hidden, weights, routes, _ = calls[0]
    assert routes.tolist() == [[2, 3]]
    assert hidden.count_nonzero() == 0
    assert weights.count_nonzero() == 0


def test_local_padding_does_not_alias_expert_zero(bridge):
    module, calls = bridge
    module._OP(
        torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
        torch.ones(1, 2), torch.tensor([[0, -1]], dtype=torch.int32), None, 2,
    )
    assert calls[0][2].tolist() == [[0, 3]]
    assert calls[0][1].tolist() == [[1.0, 0.0]]


def test_ep_without_canonical_map_fails_closed(bridge):
    module, calls = bridge
    with pytest.raises(ValueError, match="explicit expert map"):
        module._OP(
            torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
            torch.ones(1, 2), torch.tensor([[0, 1]], dtype=torch.int32), None, 4,
        )
    assert not calls


@pytest.mark.parametrize("mapping", [
    [0, 1, 0, 1], [0, 1, 0, 1, 0],  # Core mask, with and without sentinel
    [-1, 0, -1, 0], [-1, 0, -1, -1], [-1, 0, -1, 2], [-2, 0, -1, 1],
    [-1, 0, 1], [[-1, 0, -1, 1]], [-1., 0., -1., 1.],
])
def test_invalid_ep_map_never_reaches_vendor(bridge, mapping):
    module, calls = bridge
    with pytest.raises(ValueError, match="expert map"):
        module._OP(
            torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
            torch.ones(1, 2), torch.tensor([[0, 1]]), torch.tensor(mapping), 4,
        )
    assert not calls


@pytest.mark.parametrize("inference", [False, True])
def test_capture_only_reuses_prevalidated_maps(bridge, monkeypatch, inference):
    module, _ = bridge
    # Simulate the device cache contract without requiring a GPU.
    class DeviceMap(torch.Tensor):
        is_cuda = True

    with torch.inference_mode(inference):
        layer = torch.nn.Module()
        mapping = torch.tensor([-1, 0, -1, 1]).as_subclass(DeviceMap)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        module._canonical_map(mapping, 4, 2, layer=layer, placement=(1, 2, "round_robin"))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        module._canonical_map(mapping, 4, 2)
        with pytest.raises(RuntimeError, match="before Graph capture"):
            module._canonical_map(mapping.clone(), 4, 2)
        if not inference:
            mapping[0] = 0
            with pytest.raises(RuntimeError, match="before Graph capture"):
                module._canonical_map(mapping, 4, 2)


@pytest.mark.parametrize("replace", [False, True], ids=["in_place", "replacement"])
def test_eager_cannot_publish_unvalidated_device_routes(bridge, monkeypatch, replace):
    module, calls = bridge

    class DeviceMap(torch.Tensor):
        is_cuda = True

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layer = torch.nn.Module()
    mapping = torch.tensor([-1, 0, -1, 1]).as_subclass(DeviceMap)

    def validate():
        return module._canonical_map(mapping, 4, 2, layer=layer, placement=(1, 2, "round_robin"))

    def forward():
        module._OP(
            torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
            torch.ones(1, 2), torch.tensor([[1, 3]]), mapping, 4,
        )

    snapshot = validate()
    if replace:
        mapping = mapping.clone()
    mapping.copy_(torch.tensor([-1, 1, -1, 0]))
    with pytest.raises(RuntimeError, match="must be validated"):
        forward()
    with pytest.raises(ValueError, match="placement"):
        validate()
    assert not calls and snapshot.tolist() == [-1, 0, -1, 1]
    mapping.copy_(snapshot)
    assert validate().data_ptr() == snapshot.data_ptr()
    forward()
    assert calls[-1][2].tolist() == [[0, 1]]


def test_inference_map_is_isolated_and_revalidated_at_reload(bridge, monkeypatch):
    module, calls = bridge

    class DeviceMap(torch.Tensor):
        is_cuda = True

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with torch.inference_mode():
        layer = torch.nn.Module()
        mapping = torch.tensor([-1, 0, -1, 1], dtype=torch.int32).as_subclass(DeviceMap)
        snapshot = module._canonical_map(mapping, 4, 2, layer=layer)
        assert snapshot.data_ptr() != mapping.data_ptr()
        mapping.copy_(torch.tensor([0, 1, 0, 1]))
        with monkeypatch.context() as capture:
            capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            module._OP(
                torch.ones(1, 4), torch.ones(2, 8, 4), torch.ones(2, 4, 4),
                torch.ones(1, 2), torch.tensor([[0, 3]]), mapping, 4,
            )
        assert calls[-1][1].tolist() == [[0., 1.]]
        assert calls[-1][2].tolist() == [[2, 1]]
        with pytest.raises(ValueError, match="expert mask"):
            module._canonical_map(mapping, 4, 2, layer=layer)
        assert snapshot.tolist() == [-1, 0, -1, 1]
        mapping.copy_(torch.tensor([0, -1, 1, -1]))
        refreshed = module._canonical_map(mapping, 4, 2, layer=layer)
        assert refreshed.data_ptr() == snapshot.data_ptr()
        assert snapshot.tolist() == [0, -1, 1, -1]
        del mapping
        assert not module._CHECKED_MAPS
        replacement = torch.tensor([-1, 1, -1, 0], dtype=torch.int32).as_subclass(DeviceMap)
        module._canonical_map(replacement, 4, 2, layer=layer)
        assert module._canonical_map(replacement, 4, 2).data_ptr() == snapshot.data_ptr()
        assert snapshot.tolist() == [-1, 1, -1, 0]
        with pytest.raises(RuntimeError, match="layout changed"):
            module._canonical_map(replacement.long(), 4, 2, layer=layer)
        del layer, replacement
        assert not module._CHECKED_MAPS and not module._LAYER_MAPS


@pytest.mark.parametrize("stride", [1, 8], ids=["linear", "round_robin"])
def test_ep8_preserves_local_ids_across_ranks(bridge, stride):
    module, calls = bridge
    for rank in range(8):
        start = rank * 4 if stride == 1 else rank
        owned = start + torch.arange(4) * stride
        mapping = torch.full((32,), -1, dtype=torch.int32)
        mapping[owned] = torch.arange(4, dtype=torch.int32)
        routes = torch.tensor([[start, (start + 5) % 32, start + 3 * stride, 32]])
        module._OP(
            torch.ones(1, 4), torch.ones(4, 8, 4), torch.ones(4, 4, 4),
            torch.ones(1, 4), routes, mapping, 32,
        )
        _, weights, ids, _ = calls[-1]
        assert ids.tolist() == [[0, 5, 3, 7]]
        assert weights.tolist() == [[1, 0, 1, 0]]


@pytest.fixture
def candidate(bridge, monkeypatch):
    from hcu_adapter import bridges
    from hcu_adapter.bridges import vllm_moe_aiter as provider

    m3, calls = bridge
    monkeypatch.setattr(bridges, "vllm_m3_aiter", m3, raising=False)
    monkeypatch.setattr(provider, "_OP_STATE", "ready")
    hf = SimpleNamespace(
        model_type="minimax_m3_vl", architectures=["MiniMaxM3SparseForConditionalGeneration"],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf),
        kernel_config=SimpleNamespace(moe_backend="aiter"),
        parallel_config=SimpleNamespace(enable_expert_parallel=True, world_size=1,
                                        distributed_executor_backend="mp", enable_fault_tolerance=True),
    )
    m3.configure(config)
    envs = SimpleNamespace(VLLM_MOE_SKIP_PADDING=False, VLLM_ROCM_USE_AITER=False)
    context = SimpleNamespace(current=config)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(
        get_current_vllm_config_or_none=lambda: context.current,
    ))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.activation",
                        SimpleNamespace(MoEActivation=SimpleNamespace(SILU="silu", GELU="gelu")))
    m = SimpleNamespace(
        activation="swigluoai_uninterleave", in_dtype=torch.bfloat16, moe_backend="aiter",
        swiglu_alpha=1.702, swiglu_beta=1., swiglu_limit=7., activation_situ_beta=None,
        activation_situ_linear_beta=None, has_bias=False, is_lora_enabled=False,
        apply_router_weight_on_input=False, aiter_fmoe_shared_expert_enabled=False,
        hidden_dim=4, hidden_dim_unpadded=4, intermediate_size_per_partition=4,
        intermediate_size_per_partition_unpadded=4, intermediate_pad=None,
        tp_shard_with_padding=False, num_local_experts=2, num_experts=4, experts_per_token=2,
        moe_parallel_config=SimpleNamespace(
            use_ep=True, ep_size=2, ep_rank=1, tp_size=1, enable_eplb=False, dp_size=1, pcp_size=1,
        ),
    )
    return SimpleNamespace(
        provider=provider.HcuUnquantizedAiterCompatibility("gfx938"), config=config,
        moe=m, m3=m3, envs=envs, context=context, calls=calls,
    )


def test_m3_aiter_rejects_tensorizer_load(candidate):
    candidate.config.load_config = SimpleNamespace(load_format="tensorizer")
    with pytest.raises(RuntimeError, match="does not support Tensorizer loading"):
        candidate.m3.configure(candidate.config)


def test_loaded_ep_checks_core_policy_and_actual_map(candidate, monkeypatch):
    class RoutedExperts:
        pass

    class AiterUnquantizedExperts:
        pass

    path = "vllm.model_executor.layers.fused_moe"
    monkeypatch.setitem(sys.modules, path, SimpleNamespace(RoutedExperts=RoutedExperts))
    monkeypatch.setitem(sys.modules, path + ".experts.rocm_aiter_moe",
                        SimpleNamespace(AiterUnquantizedExperts=AiterUnquantizedExperts))
    layer = RoutedExperts()
    experts = AiterUnquantizedExperts()
    layer.moe_config = candidate.moe
    layer.expert_placement_strategy = "round_robin"
    layer.quant_method = SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts))
    layer.expert_map = torch.tensor([-1, 0, -1, 1])
    model = SimpleNamespace(modules=lambda: [object(), layer])
    worker = SimpleNamespace(vllm_config=candidate.config, _m3_ep_loaded=True,
                             model_runner=SimpleNamespace(get_model=lambda: model))
    validate = candidate.m3.validate_loaded_expert_maps
    with pytest.raises(RuntimeError, match="consumes_expert_mask=False"):
        validate(worker)
    experts.consumes_expert_mask = True
    with pytest.raises(RuntimeError, match="consumes_expert_mask=False"):
        validate(worker)
    experts.consumes_expert_mask = False
    validate(worker)
    layer.expert_map = torch.tensor([0, 1, 0, 1, 0])
    with pytest.raises(ValueError, match="expert mask"):
        validate(worker)


@pytest.mark.parametrize("executor,requested,override,mode,allowed", [
    ("mp", "auto", None, "ep", True),
    ("uni", "auto", None, "ep", True),
    ("ray", "auto", None, "ep", False),
    ("mp", "custom.Worker", None, "ep", False),
    ("mp", "auto", "extension.Worker", "ep", False),
    ("mp", "auto", None, "elastic", False),
    ("mp", "auto", None, "tp", True),
    ("uni", "auto", None, "tp", True),
    ("ray", "auto", None, "tp", False),
    ("mp", "custom.Worker", None, "tp", False),
    ("mp", "auto", "extension.Worker", "tp", False),
    ("mp", "custom.Worker", None, "other", True),
    ("ray", "auto", None, "triton", True),
])
def test_m3_map_admission_uses_final_worker(candidate, monkeypatch, executor,
                                            requested, override, mode, allowed):
    from hcu_adapter.bridges import vllm as platform
    from hcu_adapter.bridges import vllm_model_load as host

    class CorePlatform:
        @classmethod
        def check_and_update_config(cls, cfg):
            if cfg.parallel_config.worker_cls == "auto":
                cfg.parallel_config.worker_cls = host.OFFICIAL_MODEL_LOAD_WORKER

    def stub(path, **values):
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(**values))

    stub("vllm.platforms.rocm", RocmPlatform=CorePlatform)
    stub("hcu_adapter.bridges.vllm_cli", validate_config_switches=lambda cfg: None)
    stub("hcu_adapter.bridges.vllm_sparse_flashmla", configure_cache_dtype=lambda cfg: None)
    stub("hcu_adapter.features.dsa.glm_flashmla", configure=lambda *args: None)
    stub("hcu_adapter.bridges.vllm_moe_aiter", configure_padding_policy=lambda backend: None)
    monkeypatch.setattr(platform, "require_runtime_healthy", lambda: None)
    monkeypatch.setattr(platform, "_configure_indexer_kv_dtype", lambda cfg: None)
    monkeypatch.setattr(platform, "_installed_vllm_version", lambda: "0.33.0")
    monkeypatch.setattr(platform, "detect_hcu", lambda: SimpleNamespace(architecture="gfx938"))
    monkeypatch.setitem(vars(platform), "HcuPlatform", None)
    cls = platform._hcu_platform_class()
    if override:
        cls.register_worker_selector(lambda worker, cfg: override)
    candidate.envs.VLLM_ELASTIC_EP_SCALE_UP_LAUNCH = False
    cfg = candidate.config
    cfg.parallel_config.worker_cls = requested
    cfg.parallel_config.distributed_executor_backend = executor
    cfg.parallel_config.enable_expert_parallel = mode != "tp"
    cfg.parallel_config.enable_elastic_ep = mode == "elastic"
    if mode == "other":
        cfg.model_config.hf_config.model_type = "other"
    if mode == "triton":
        cfg.kernel_config.moe_backend = "triton"
    if allowed:
        cls.check_and_update_config(cfg)
        if mode in ("ep", "tp"):
            assert cfg.parallel_config.worker_cls == host.POST_MODEL_LOAD_WORKER
    else:
        kind = "TP" if mode == "tp" else "EP"
        with pytest.raises(RuntimeError, match=f"M3 AITER {kind}.*--distributed-executor-backend mp.*triton"):
            cls.check_and_update_config(cfg)
        assert not candidate.calls


@pytest.fixture
def m3_worker(candidate, monkeypatch, request):
    """Run the Adapter Worker with two device-map doubles and a minimal Core."""
    class RoutedExperts(torch.nn.Module):
        pass

    class AiterUnquantizedExperts:
        consumes_expert_mask = False

    class DeviceMap(torch.Tensor):
        is_cuda = True

    class CoreWorker:
        _weight_update_active = False

        def _check_weight_transfer_engine(self):
            if self.weight_transfer_engine is None:
                raise RuntimeError("Weight transfer not configured")

        def load_model(self, **kwargs):
            self.weight_transfer_engine = SimpleNamespace(
                model=None, reset_weight_update_target=lambda: None, shutdown=lambda: None,
                supports_draft_weight_update=True,
            )

        def save_sharded_state(self, path, pattern=None, max_size=None):
            return self.model_runner.model.state_dict()

        def save_tensorized_model(self, tensorizer_config):
            self.tensorizer_config = tensorizer_config

        def init_weight_transfer_engine(self, init_info):
            self._check_weight_transfer_engine()
            self.weight_transfer_engine.init_transfer_engine(init_info)

        def shutdown_weight_transfer_engine(self):
            if self._weight_update_active:
                raise RuntimeError("Cannot release a trainer connection during a weight update")
            if self.weight_transfer_engine is not None:
                self.weight_transfer_engine.shutdown()

        def reload_weights(self, **kwargs):
            return 17

        def _start_weight_update(self, is_draft):
            self._weight_update_active = True
            self._weight_update_is_draft = is_draft

        def update_weights(self, info):
            if not self._weight_update_active:
                raise RuntimeError("No active session")
            if self.rank == info.get("fail_rank"):
                self._weight_update_active = False
                self.weight_transfer_engine.reset_weight_update_target()
                raise ValueError("Receive failed")

        def finish_weight_update(self):
            self._weight_update_active = False

        def execute_model(self, _):
            return "dispatched"

        sample_tokens = execute_model

        def execute_dummy_batch(self):
            pass

    def stub(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    def noop(*args, **kwargs):
        pass

    path = "vllm.model_executor.layers.fused_moe"
    stub(path, RoutedExperts=RoutedExperts)
    stub(path + ".experts.rocm_aiter_moe", AiterUnquantizedExperts=AiterUnquantizedExperts)
    stub("vllm.v1.worker.gpu_worker", Worker=CoreWorker)
    stub("hcu_adapter.bridges.vllm_mhc", check_graph_providers=noop,
         prepare_weight_mutation=noop, finish_weight_mutation=noop)
    stub("hcu_adapter.bridges.vllm_model_load", dispatch_model_mutation=noop,
         dispatch_post_model_load=noop)
    stub("hcu_adapter.features.dsv41.v41_fp8_indexer", check_graph_fp4_provider=noop)
    stub("hcu_adapter.bridges.vllm_flashmla_decode", qualify_after_model_load=noop)
    monkeypatch.setattr(sys.modules["vllm.config"], "set_current_vllm_config", nullcontext, raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    source = Path(candidate.m3.__file__).with_name("vllm_worker.py")
    spec = importlib.util.spec_from_file_location("m3_worker_under_test", source)
    worker_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_module)
    worker_module._check_optimized_owners = noop
    worker = worker_module.Worker()
    worker.device = "cpu"
    worker.vllm_config = candidate.config
    worker.vllm_config.model_config.enforce_eager = False
    layers = [RoutedExperts(), RoutedExperts()]
    with torch.inference_mode():
        for layer in layers:
            layer.moe_config = candidate.moe
            layer.expert_placement_strategy = "round_robin"
            kernel = SimpleNamespace(fused_experts=AiterUnquantizedExperts())
            layer.quant_method = SimpleNamespace(moe_kernel=kernel)
            layer.expert_map = torch.tensor([-1, 0, -1, 1]).as_subclass(DeviceMap)
    worker.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(modules=lambda: layers))
    if getattr(request, "param", None) in ("other", "other_tp"):
        worker.vllm_config.model_config.hf_config.model_type = "other"
    if getattr(request, "param", None) in ("tp", "other_tp"):
        worker.vllm_config.parallel_config.enable_expert_parallel = False
        worker.vllm_config.parallel_config.tensor_parallel_size = 2
        candidate.moe.moe_parallel_config.use_ep = False
        candidate.moe.moe_parallel_config.ep_size = 1
        candidate.moe.moe_parallel_config.tp_size = 2
        for layer in layers:
            layer.expert_map = None
            layer.w13_weight = torch.nn.Parameter(
                torch.zeros(2, 8, 4, dtype=torch.bfloat16), requires_grad=False,
            )
        model = torch.nn.ModuleList(layers)
        worker.model_runner = SimpleNamespace(model=model, get_model=lambda: model)
    worker.load_model()
    return worker, layers


@pytest.fixture
def worker_pair(m3_worker, monkeypatch):
    """Run two Worker calls against a blocking CPU MIN with a bounded wait."""
    worker, layers = m3_worker
    peer = type(worker)()
    peer.rank, worker.rank = 0, 1
    peer.device = worker.device
    peer.vllm_config = worker.vllm_config
    peer.vllm_config.parallel_config.world_size = 2
    peer.model_runner = SimpleNamespace(get_model=lambda: SimpleNamespace(modules=lambda: []))
    peer.load_model()

    cpu = object()
    thread = local()

    def world():
        return SimpleNamespace(world_size=2, cpu_group=cpu, rank_in_group=thread.rank)

    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state",
                        SimpleNamespace(get_world_group=world))
    votes = []

    def reduce_votes():
        assert len(votes) == 2
        (op,) = {op for op, _ in votes}
        stacked = torch.stack([vote for _, vote in votes])
        result = stacked.amin(0) if op == torch.distributed.ReduceOp.MIN else stacked.sum(0)
        for _, vote in votes:
            vote.copy_(result)
        votes.clear()

    barrier = Barrier(2, action=reduce_votes, timeout=5)

    def all_reduce(tensor, *, op, group):
        assert group is cpu and op in (torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.SUM)
        assert tensor.device.type == "cpu" and not tensor.is_inference()
        votes.append((op, tensor))
        barrier.wait()

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    def run(method, *args):
        def invoke(rank):
            thread.rank = rank.rank
            return getattr(rank, method)(*args)

        with ThreadPoolExecutor(2) as pool:
            calls = [pool.submit(invoke, rank) for rank in (peer, worker)]
            return [call.exception() for call in calls]

    return peer, worker, layers, run


@pytest.mark.parametrize("fail_rank", [0, 1, None])
def test_mp_error_drains_every_reply_before_retry(worker_pair, fail_rank):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    queues = [[], []]

    def rpc(method, *args):
        # Core v0.33 MP stops at the first failure in rank-ordered FIFOs.
        for queue, error in zip(queues, run(method, *args)):
            queue.append(error)
        for queue in queues:
            error = queue.pop(0)
            if error is not None:
                raise error

    for rank in (peer, worker):
        if fail_rank is None or rank.rank == fail_rank:
            rank.weight_transfer_engine = None
    with pytest.raises(RuntimeError, match="not configured|another rank"):
        rpc("_start_weight_update")
    assert queues == [[], []]
    assert not peer._weight_update_active and not worker._weight_update_active
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"
    rpc("load_model")
    rpc("_start_weight_update")
    rpc("update_weights", {})
    rpc("finish_weight_update")
    assert queues == [[], []]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("fail_rank", [0, 1])
def test_mp_recovery_retires_interrupted_transfer_on_every_rank(worker_pair, fail_rank):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    events = []
    for rank in (peer, worker):
        engine = rank.weight_transfer_engine
        engine.reset_weight_update_target = lambda r=rank.rank: events.append((r, "reset"))
        engine.shutdown = lambda r=rank.rank: events.append((r, "shutdown"))
    assert run("_start_weight_update") == [None, None]
    first, last = run("update_weights", {"fail_rank": fail_rank})
    assert first is None and isinstance(last, (ValueError, RuntimeError))
    assert worker._m3_update_incomplete and peer._m3_update_incomplete
    # No more receives or commits on the peer that is still active in Core.
    assert "update incomplete" in str(run("update_weights", {})[-1])
    assert "update incomplete" in str(run("finish_weight_update")[-1])
    assert (peer if fail_rank == 1 else worker)._weight_update_active
    assert run("load_model") == [None, None]
    for rank in (peer, worker):
        assert not rank._weight_update_active and not rank._weight_update_is_draft
        assert rank._ple_update is None
        assert [e for r, e in events if r == rank.rank] == ["reset", "shutdown"]
        assert rank.execute_model(None) == "dispatched"
    first, last = run("update_weights", {})
    assert first is None and "No active session" in str(last)
    assert run("_start_weight_update") == [None, None]
    assert run("update_weights", {}) == [None, None]
    assert run("finish_weight_update") == [None, None]


@pytest.mark.parametrize("changed_rank", [0, 1])
def test_mp_full_recovery_agrees_on_ep_before_cleanup(worker_pair, changed_rank):
    peer, worker, _, run = worker_pair
    ranks = (peer, worker)
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    peer.vllm_config = deepcopy(worker.vllm_config)
    assert run("_start_weight_update") == [None, None]
    assert run("update_weights", {"fail_rank": changed_rank})[-1] is not None
    engines = [rank.weight_transfer_engine for rank in ranks]
    architectures = ranks[changed_rank].vllm_config.model_config.hf_config.architectures
    architectures.append("AlternateArchitecture")
    first, last = run("load_model")
    assert first is None and "disagree" in str(last)
    for rank, engine in zip(ranks, engines):
        assert rank._m3_ep_loaded and rank.weight_transfer_engine is engine
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    architectures.pop()
    assert run("load_model") == [None, None]
    assert run("reload_weights") == [None, None]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


def test_mp_full_reload_can_collectively_leave_ep(worker_pair):
    peer, worker, _, run = worker_pair
    worker.vllm_config.model_config.hf_config.model_type = "other"
    assert run("load_model") == [None, None]
    assert not peer._m3_ep_loaded and not worker._m3_ep_loaded
    assert run("reload_weights") == [None, None]


@pytest.mark.parametrize("m3_worker", ["other", "other_tp"], indirect=True)
def test_non_m3_weight_updates_do_not_join_reload_votes(worker_pair, monkeypatch):
    _, _, _, run = worker_pair
    monkeypatch.setattr(torch.distributed, "all_reduce",
                        lambda *args, **kwargs: pytest.fail("unexpected weight update vote"))
    assert run("reload_weights") == [None, None]
    assert run("_start_weight_update") == [None, None]
    assert run("update_weights", {}) == [None, None]
    assert run("finish_weight_update") == [None, None]


@pytest.mark.parametrize("field,value", [
    ("enable_expert_parallel", False), ("data_parallel_size", 2),
    ("prefill_context_parallel_size", 2), ("moe_backend", "triton"),
])
def test_m3_reload_group_excludes_unrelated_topologies(candidate, field, value):
    config = candidate.config
    config.model_config.hf_config.model_type = "other"
    assert candidate.m3.can_reload_m3(config)
    target = config.kernel_config if field == "moe_backend" else config.parallel_config
    setattr(target, field, value)
    assert not candidate.m3.can_reload_m3(config)


@pytest.mark.parametrize("m3_worker", ["other_tp"], indirect=True)
@pytest.mark.parametrize("failure", ["policy", "rank_0", "rank_1"])
def test_first_tp_reload_never_splits_update_participation(worker_pair, monkeypatch, failure):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    peer.vllm_config = deepcopy(worker.vllm_config)
    worker.vllm_config.model_config.hf_config.model_type = "minimax_m3_vl"
    core = type(worker).__base__
    original = core.load_model

    def load(rank, **kwargs):
        if failure == f"rank_{rank.rank}":
            raise OSError("checkpoint read failed")
        return original(rank, **kwargs)

    if failure != "policy":
        peer.vllm_config.model_config.hf_config.model_type = "minimax_m3_vl"
    with monkeypatch.context() as fault:
        fault.setattr(core, "load_model", load)
        first, last = run("load_model")
    assert first is None and last is not None
    for rank in (peer, worker):
        assert not rank._m3_aiter_loaded and not rank._m3_update_participant
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    peer.vllm_config.model_config.hf_config.model_type = "minimax_m3_vl"
    assert run("load_model") == [None, None]
    assert run("reload_weights") == [None, None]
    assert all(rank._m3_aiter_loaded and not rank._m3_ep_loaded for rank in (peer, worker))


@pytest.mark.parametrize("m3_worker", ["other", "m3"], indirect=True, ids=["first", "return"])
@pytest.mark.parametrize("failure", ["policy_rank_0", "policy_rank_1", "invalid_map",
                                     "load_rank_0", "load_rank_1"])
def test_mp_enter_ep_commits_together_after_full_reload(worker_pair, failure, monkeypatch):
    peer, worker, layers, run = worker_pair
    ranks = (peer, worker)
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    peer.vllm_config = deepcopy(worker.vllm_config)
    configs = [rank.vllm_config.model_config.hf_config for rank in ranks]
    if worker._m3_ep_loaded:
        for hf in configs:
            hf.model_type = "other"
        assert run("load_model") == [None, None]
    assert not any(rank._m3_ep_loaded for rank in ranks)
    engines = [rank.weight_transfer_engine for rank in ranks]
    for hf in configs:
        hf.model_type = "minimax_m3_vl"
    if failure == "invalid_map":
        with torch.inference_mode():
            layers[-1].expert_map.copy_(torch.tensor([0, 1, 0, 1]))
        first, last = run("load_model")
        assert first is None and "expert mask" in str(last)
        with torch.inference_mode():
            layers[-1].expert_map.copy_(layers[0].expert_map)
    elif failure.startswith("load_rank"):
        core = type(worker).__base__
        original = core.load_model

        def fail_one(rank, **kwargs):
            if failure == f"load_rank_{rank.rank}":
                raise OSError("checkpoint read failed")
            return original(rank, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(core, "load_model", fail_one)
            first, last = run("load_model")
        assert first is None
        assert "checkpoint read failed" in str(last) or "another rank" in str(last)
    else:
        architectures = configs[0 if failure == "policy_rank_0" else 1].architectures
        architectures.append("AlternateArchitecture")
        first, last = run("load_model")
        assert first is None and "disagree" in str(last)
        assert all(rank.weight_transfer_engine is engine for rank, engine in zip(ranks, engines))
        architectures.pop()

    for rank in ranks:
        assert not rank._m3_ep_loaded
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    for method, args in (("reload_weights", ()), ("update_weights", ({},)),
                         ("finish_weight_update", ())):
        first, last = run(method, *args)
        assert first is None and "update incomplete" in str(last)
    assert run("load_model") == [None, None]
    assert all(rank._m3_ep_loaded for rank in ranks)
    assert run("reload_weights") == [None, None]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


def test_full_load_aborts_old_hook_before_replacing_engine(m3_worker):
    worker, _ = m3_worker
    events = []
    engine = worker.weight_transfer_engine
    engine.model = SimpleNamespace(_hcu_ple_weight_update=events.append)
    engine.reset_weight_update_target = lambda: events.append("reset")
    engine.shutdown = lambda: events.append("shutdown")
    worker._start_weight_update()
    worker.load_model()
    assert events == ["start", "abort", "reset", "shutdown"]
    assert worker.weight_transfer_engine is not engine
    assert worker._ple_update is None and not worker._weight_update_active


def test_mp_cleanup_failure_keeps_all_ranks_blocked(worker_pair):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False

    def refuse():
        raise RuntimeError("old transfer still running")

    peer.weight_transfer_engine.shutdown = refuse
    first, last = run("load_model")
    assert first is None and "another rank" in str(last)
    assert worker._m3_update_incomplete and peer._m3_update_incomplete
    peer.weight_transfer_engine.shutdown = lambda: None
    assert run("load_model") == [None, None]


@pytest.mark.parametrize("strategy", ["linear", "round_robin"])
@pytest.mark.parametrize("experts", [256, 259])
def test_ep8_checks_actual_owner_and_local_slot_order(bridge, strategy, experts):
    m3, _ = bridge
    for rank in range(8):
        if strategy == "linear":
            owned = torch.tensor_split(torch.arange(experts), 8)[rank]
        else:
            owned = torch.arange(rank, experts, 8)
        table = torch.full((experts + 1,), -1, dtype=torch.int32)
        table[owned] = torch.arange(len(owned), dtype=table.dtype)
        m3._canonical_map(table, experts, len(owned), placement=(rank, 8, strategy))
        with pytest.raises(ValueError, match="placement"):
            m3._canonical_map(table, experts, len(owned), placement=((rank + 1) % 8, 8, strategy))
        table[owned[:2]] = torch.tensor([1, 0], dtype=table.dtype)
        with pytest.raises(ValueError, match="placement"):
            m3._canonical_map(table, experts, len(owned), placement=(rank, 8, strategy))


def test_mp_wrong_owner_is_not_published(worker_pair, candidate):
    peer, worker, layers, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    snapshot = candidate.m3._LAYER_MAPS[layers[0]]
    with torch.inference_mode():
        layers[0].expert_map.copy_(torch.tensor([0, -1, 1, -1]))
    first, last = run("reload_weights")
    assert first is None and "placement" in str(last)
    assert snapshot.tolist() == [-1, 0, -1, 1]
    assert worker._m3_update_incomplete and peer._m3_update_incomplete


@pytest.mark.parametrize("method", ["load_model", "reload_weights", "finish_weight_update"])
def test_one_bad_rank_blocks_all_workers_until_joint_recovery(worker_pair, method):
    peer, worker, layers, run = worker_pair
    if method == "finish_weight_update":
        assert run("_start_weight_update") == [None, None]
    with torch.inference_mode():
        layers[-1].expert_map.copy_(torch.tensor([0, 1, 0, 1]))
    remote, local = run(method)
    assert isinstance(local, ValueError) and "expert mask" in str(local)
    assert isinstance(remote, RuntimeError) and "another rank" in str(remote)
    assert all(run("load_model"))  # The invalid layer also prevents partial recovery.
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    with torch.inference_mode():
        layers[-1].expert_map.copy_(layers[0].expert_map)
    assert run("load_model") == [None, None]
    assert run("reload_weights") == [None, None]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("method", ["reload_weights", "_start_weight_update"])
def test_config_override_on_one_rank_rejects_target_before_writes(worker_pair, monkeypatch, method):
    peer, worker, _, run = worker_pair
    peer.vllm_config = deepcopy(worker.vllm_config)
    architectures = peer.vllm_config.model_config.hf_config.architectures
    architectures.append("AlternateArchitecture")
    writes = []
    core = type(worker).__base__
    original = getattr(core, method)

    def mutate(self, *args, **kwargs):
        writes.append(self.rank)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(core, method, mutate)
    local, remote = run(method)
    assert "loaded model" in str(local) and "another rank" in str(remote)
    assert not writes
    assert all(rank._m3_ep_loaded and not rank._m3_update_incomplete for rank in (peer, worker))
    architectures.pop()
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"
    assert run(method) == [None, None]
    assert sorted(writes) == [0, 1]
    if method == "_start_weight_update":
        assert run("finish_weight_update") == [None, None]


@pytest.mark.parametrize("transfer", [False, True])
def test_config_change_after_writes_requires_full_recovery(worker_pair, monkeypatch, transfer):
    peer, worker, _, run = worker_pair
    worker.vllm_config = deepcopy(peer.vllm_config)
    hf = worker.vllm_config.model_config.hf_config
    original = hf.model_type
    if transfer:
        assert run("_start_weight_update") == [None, None]
        assert run("update_weights", {}) == [None, None]
        hf.model_type = "other"
        remote, local = run("finish_weight_update")
    else:
        def reload(self):
            if self is worker:
                hf.model_type = "other"

        monkeypatch.setattr(type(worker).__base__, "reload_weights", reload)
        remote, local = run("reload_weights")
    assert "loaded model" in str(local) and "another rank" in str(remote)
    hf.model_type = original
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    assert run("load_model") == [None, None]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


def test_reload_exception_on_one_rank_stops_all_workers(worker_pair, monkeypatch):
    peer, worker, _, run = worker_pair

    def reload(self):
        if self is worker:
            raise OSError("loader failed")

    monkeypatch.setattr(type(worker).__base__, "reload_weights", reload)
    remote, local = run("reload_weights")
    assert isinstance(local, OSError) and "another rank" in str(remote)
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_dummy_batch()


def test_failed_final_vote_cannot_resume_dispatch(worker_pair, monkeypatch):
    peer, worker, _, run = worker_pair
    vote = torch.distributed.all_reduce

    def fail_commit(tensor, **kwargs):
        if worker._m3_update_incomplete or peer._m3_update_incomplete:
            raise RuntimeError("CPU group unavailable")
        vote(tensor, **kwargs)

    monkeypatch.setattr(torch.distributed, "all_reduce", fail_commit)
    assert all("CPU group unavailable" in str(error) for error in run("reload_weights"))
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("source", ["config", "one_engine"])
@pytest.mark.parametrize(("backend", "engine_name"), [
    ("sparse_nccl", "SparseNCCLWeightTransferEngine"),
    ("nccl_m2n", "M2NWeightTransferEngine"),
])
def test_unsafe_transfer_rejected_before_connect_or_update(worker_pair, source, backend, engine_name):
    peer, worker, layers, run = worker_pair
    worker.vllm_config.weight_transfer_config = SimpleNamespace(
        backend=backend if source == "config" else "nccl",
    )
    if source == "one_engine":
        # A single rank retains a wrapped engine after a config change.
        engine = type(engine_name, (SimpleNamespace,), {})
        worker.weight_transfer_engine = type("WrappedEngine", (engine,), {})()
    connected = []
    for rank in (peer, worker):
        rank.weight_transfer_engine.init_transfer_engine = connected.append
    params = []
    for layer in layers:
        layer.w13_weight = torch.nn.Parameter(
            torch.arange(64, dtype=torch.bfloat16).reshape(2, 8, 4), requires_grad=False,
        )
        params.append((layer.w13_weight.data_ptr(), layer.w13_weight.clone()))

    for method, args in (("init_weight_transfer_engine", ({},)), ("_start_weight_update", ())):
        remote, local = run(method, *args)
        assert backend in str(local)
        assert ("another rank" if source == "one_engine" else backend) in str(remote)
        assert not connected
        for rank in (peer, worker):
            assert not rank._weight_update_active and not rank._m3_update_incomplete
            assert not rank._m3_init_failed
            assert rank.execute_model(None) == "dispatched"
        for layer, (address, values) in zip(layers, params):
            assert layer.w13_weight.data_ptr() == address
            assert torch.equal(layer.w13_weight, values)


@pytest.mark.parametrize("m3_worker", ["other"], indirect=True)
@pytest.mark.parametrize("backend", ["sparse_nccl", "nccl_m2n"])
def test_transfer_unrelated_model_is_unchanged(m3_worker, backend):
    worker, _ = m3_worker
    worker.vllm_config.weight_transfer_config = SimpleNamespace(backend=backend)
    calls = []
    worker.weight_transfer_engine.init_transfer_engine = calls.append
    worker.init_weight_transfer_engine({"ok": True})
    assert calls == [{"ok": True}]
    worker._start_weight_update()
    assert worker._weight_update_active


@pytest.mark.parametrize("active", [False, True])
def test_transfer_preflight_rejection_keeps_all_workers_ready(worker_pair, active):
    peer, worker, _, run = worker_pair
    if active:
        worker._weight_update_active = True
    else:
        worker.weight_transfer_engine = None
    remote, local = run("_start_weight_update")
    assert "another rank" in str(remote)
    assert ("already active" if active else "not configured") in str(local)
    assert not peer._weight_update_active
    assert worker._weight_update_active is active
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"
    worker._weight_update_active = False
    worker.weight_transfer_engine = peer.weight_transfer_engine
    assert run("_start_weight_update") == [None, None]
    assert run("finish_weight_update") == [None, None]
    assert run("reload_weights") == [None, None]


def test_failure_after_transfer_preflight_still_blocks_dispatch(m3_worker, monkeypatch):
    worker, _ = m3_worker

    def fail(self, is_draft):
        raise RuntimeError("partial engine setup")

    monkeypatch.setattr(type(worker).__base__, "_start_weight_update", fail)
    with pytest.raises(RuntimeError, match="partial engine setup"):
        worker._start_weight_update()
    with pytest.raises(RuntimeError, match="update incomplete"):
        worker.execute_model(None)


@pytest.mark.parametrize("transfer", [False, True])
@pytest.mark.parametrize("eager", [False, True])
def test_invalid_late_layer_preserves_all_maps_and_blocks_dispatch(
        candidate, m3_worker, transfer, eager):
    worker, layers = m3_worker
    worker.vllm_config.model_config.enforce_eager = eager
    maps = [candidate.m3._LAYER_MAPS[layer] for layer in layers]
    if transfer:
        worker._start_weight_update()
        with pytest.raises(RuntimeError, match="update incomplete"):
            worker.execute_model(None)
    for layer in layers:
        layer.expert_placement_strategy = "linear"
    with torch.inference_mode():
        layers[0].expert_map.copy_(torch.tensor([-1, -1, 0, 1]))
        layers[1].expert_map.copy_(torch.tensor([0, 1, 0, 1]))
    with pytest.raises(ValueError, match="expert mask"):
        (worker.finish_weight_update if transfer else worker.reload_weights)()
    assert all(table.tolist() == [-1, 0, -1, 1] for table in maps)
    for dispatch in (lambda: worker.execute_model(None), lambda: worker.sample_tokens(None),
                     worker.execute_dummy_batch, worker.reload_weights):
        with pytest.raises(RuntimeError, match="update incomplete"):
            dispatch()
    with torch.inference_mode():
        layers[1].expert_map.copy_(layers[0].expert_map)
    worker.load_model()
    assert worker.execute_model(None) == "dispatched"
    assert all(table.tolist() == [-1, -1, 0, 1] for table in maps)
    assert worker.reload_weights() == 17


def test_publication_error_cannot_resume_graph_dispatch(candidate, m3_worker, monkeypatch):
    worker, layers = m3_worker
    publish = candidate.m3._publish_map

    def fail_second(mapping, key, version, layer, table, snapshot):
        if layer is layers[1]:
            raise RuntimeError("device copy failed")
        return publish(mapping, key, version, layer, table, snapshot)

    monkeypatch.setattr(candidate.m3, "_publish_map", fail_second)
    with pytest.raises(RuntimeError, match="device copy failed"):
        worker.reload_weights()
    with pytest.raises(RuntimeError, match="update incomplete"):
        worker.execute_model(None)


@pytest.mark.parametrize("failed", [0, 1])
def test_failed_draft_transfer_blocks_all_workers_until_reload(worker_pair, failed):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    assert run("_start_weight_update", True) == [None, None]
    first, last = run("update_weights", {"fail_rank": failed})
    assert first is None and isinstance(last, (ValueError, RuntimeError))
    for method, args in (("update_weights", ({},)), ("finish_weight_update", ()),
                         ("save_sharded_state", ("unused",)),
                         ("save_tensorized_model", ({},))):
        first, last = run(method, *args)
        assert first is None and "update incomplete" in str(last)
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    assert run("load_model") == [None, None]
    assert run("_start_weight_update", True) == [None, None]
    assert run("update_weights", {}) == [None, None]
    assert run("finish_weight_update") == [None, None]
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


def test_mp_export_error_leaves_inference_and_next_rpc_usable(worker_pair, monkeypatch):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    for rank in (peer, worker):
        model = torch.nn.Module()
        rank.model_runner = SimpleNamespace(model=model, get_model=lambda model=model: model)

    def save(self, path, **kwargs):
        if self.rank == 0:
            raise OSError("disk full")

    monkeypatch.setattr(type(worker).__base__, "save_sharded_state", save)
    first, last = run("save_sharded_state", "unused")
    assert first is None and "sharded export failed on another rank" in str(last)
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"
    assert run("reload_weights") == [None, None]


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("failed", [0, 1])
def test_tensorizer_requires_complete_weights_on_all_ranks(worker_pair, failed):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    config = {"tensorizer_uri": "weights-%02d"}
    assert run("_start_weight_update") == [None, None]
    first, last = run("save_tensorized_model", config)
    assert first is None and "update incomplete" in str(last)
    first, last = run("update_weights", {"fail_rank": failed})
    assert first is None and last is not None
    first, last = run("save_tensorized_model", config)
    assert first is None and "update incomplete" in str(last)
    assert all(not hasattr(rank, "tensorizer_config") for rank in (peer, worker))
    assert run("load_model") == [None, None]
    first, last = run("save_tensorized_model", config)
    assert first is None and "does not support Tensorizer" in str(last)
    assert all(not hasattr(rank, "tensorizer_config") for rank in (peer, worker))


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("failed", [0, 1])
def test_mp_shutdown_cannot_leave_a_stale_export_reply(worker_pair, failed):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    closed = []
    for rank in (peer, worker):
        rank.weight_transfer_engine.shutdown = lambda r=rank.rank: closed.append(r)
    assert run("_start_weight_update") == [None, None]
    first, last = run("update_weights", {"fail_rank": failed})
    assert first is None and last is not None
    assert peer._weight_update_active != worker._weight_update_active
    # MP stops reading at the first error. Both RPCs must fail on the last queue.
    first, last = run("shutdown_weight_transfer_engine")
    assert first is None and "update incomplete" in str(last)
    assert not closed
    first, last = run("save_tensorized_model", {})
    assert first is None and "update incomplete" in str(last)
    assert all(not hasattr(rank, "tensorizer_config") for rank in (peer, worker))
    assert run("load_model") == [None, None]
    assert sorted(closed) == [0, 1]
    for rank in (peer, worker):
        rank.weight_transfer_engine.shutdown = lambda r=rank.rank: closed.append(r)
    assert run("shutdown_weight_transfer_engine") == [None, None]
    assert sorted(closed) == [0, 0, 1, 1]


@pytest.mark.parametrize("failed", [0, 1])
def test_mp_initialization_failure_cannot_poison_export(worker_pair, failed):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    calls = []

    def connect(info, rank):
        calls.append(rank)
        if rank == info.get("fail"):
            raise ValueError("rendezvous failed")

    for rank in (peer, worker):
        rank.weight_transfer_engine.init_transfer_engine = lambda info, r=rank.rank: connect(info, r)
    first, last = run("init_weight_transfer_engine", {"fail": failed})
    assert first is None and isinstance(last, (ValueError, RuntimeError))
    first, last = run("save_tensorized_model", {})
    assert first is None and "does not support Tensorizer" in str(last)
    assert "initialization failed" in str(run("_start_weight_update")[-1])
    assert run("init_weight_transfer_engine", {}) == [None, None]
    assert run("_start_weight_update") == [None, None]
    calls.clear()
    assert "update incomplete" in str(run("init_weight_transfer_engine", {})[-1])
    assert run("update_weights", {"fail_rank": failed})[-1] is not None
    assert "update incomplete" in str(run("init_weight_transfer_engine", {})[-1])
    assert not calls


def _raw_projection(shard, ep, fault):
    intermediate = 4 if ep else 8
    shape = (4, intermediate) if shard == "w2" else (intermediate, 4)
    value = torch.empty(shape, dtype=torch.bfloat16)
    if fault == "bad_dtype":
        return value.float()
    if fault == "short_" + shard:
        return value[:, :-1] if shard == "w2" else value[:-1]
    return value


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("fault", [None, "w1", "w2", "w3", "failed", "duplicate", "absent",
                                   "short_w1", "short_w2", "short_w3", "bad_dtype"])
def test_initial_checkpoint_requires_successful_local_experts(
    m3_worker, candidate, monkeypatch, fault,
):
    worker, layers = m3_worker
    layer = layers[0]
    ep = layer.expert_map is not None
    local = [1, 3] if ep else [0, 1]
    layer.w13_weight = torch.nn.Parameter(torch.zeros(2, 8, 4), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(torch.zeros(2, 4, 4), requires_grad=False)

    def load(param, loaded_weight, weight_name, shard_id, expert_id, return_success):
        assert return_success
        assert fault not in ("short_" + shard_id, "bad_dtype")
        return expert_id in local and not (
            fault == "failed" and expert_id == local[0] and shard_id == "w2"
        )

    for param in layer.parameters():
        param.weight_loader = load

    def load_model(self, **kwargs):
        runner = torch.nn.Module()
        runner.routed_experts = layer
        runner.alias = layer
        records = [(i, s) for i in range(4 if ep else 2) for s in ("w1", "w2", "w3")]
        if fault == "absent":
            records.clear()
        if fault in ("w1", "w2", "w3"):
            records.remove((local[-1], fault))
        if fault == "duplicate":
            records.append((local[0], "w1"))
        for i, shard in records:
            param = layer.w2_weight if shard == "w2" else layer.w13_weight
            value = _raw_projection(shard, ep, fault)
            assert param.weight_loader(param, value, "weight", shard, i) is None
        candidate.m3.convert(layer.w13_weight, layer.w2_weight)

    monkeypatch.setattr(type(worker).__base__, "load_model", load_model)
    if fault:
        with pytest.raises(RuntimeError, match="expert shard"):
            worker.load_model()
        assert worker._m3_update_incomplete
    else:
        worker.load_model()
        assert not worker._m3_update_incomplete
    for param in layer.parameters():
        assert param.weight_loader is load
        assert not hasattr(param, "_m3_keys") and not hasattr(param, "_m3_loader")
    assert candidate.m3._VALIDATE_EXPERT_CONVERSION.get() is None
    assert candidate.m3._INITIAL_SHAPES.get() is None


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("fmt", ["sharded_state", "runai_streamer_sharded"])
@pytest.mark.parametrize("fault", [None, "expert", "column", "dtype", "alias"])
def test_m3_state_loader_validates_before_copy(m3_worker, candidate, monkeypatch, fmt, fault):
    worker, layers = m3_worker
    layer = layers[0]
    layer.w13_weight = torch.nn.Parameter(torch.zeros(2, 8, 4, dtype=torch.bfloat16))
    layer.w2_weight = torch.nn.Parameter(torch.zeros(2, 4, 4, dtype=torch.bfloat16))
    model = torch.nn.ModuleList([layer])
    model.other = torch.nn.Parameter(torch.zeros(3))
    key = "0.w13_weight" if fault == "expert" else "0.w2_weight"
    if fault == "alias":
        model.tied = layer.w13_weight
        key = "tied"
    target = model.state_dict()[key]
    value = torch.ones_like(target)
    if fault in ("expert", "alias"):
        value = value[:-1]
    elif fault == "column":
        value = value[:, :, :-1]
    elif fault == "dtype":
        value = value.float()

    class Loader:
        def iterate_over_files(self, paths):
            yield "other", torch.ones(1)
            yield key, value

        def load_weights(self, model, model_config):
            state = model.state_dict()
            for name, tensor in self.iterate_over_files([]):
                dest = state[name]
                for dim, length in enumerate(tensor.shape):
                    dest = dest.narrow(dim, 0, length)
                dest.copy_(tensor)

    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.sharded_state_loader",
                        SimpleNamespace(ShardedStateLoader=Loader))
    original = Loader.load_weights
    cfg = SimpleNamespace(load_config=SimpleNamespace(load_format=fmt))
    with pytest.raises(RuntimeError, match="invalid expert shard") if fault else nullcontext():
        with candidate.m3.track_initial_experts(cfg, enabled=True):
            Loader().load_weights(model, None)
    assert Loader.load_weights is original
    assert model.other.tolist() == [1, 0, 0]
    assert target.count_nonzero() == (0 if fault else target.numel())


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("operation", ["reload", "receive", "transfer"])
@pytest.mark.parametrize("fault", [None, "w1", "w2", "w3", "duplicate", "short", "absent",
                                   "short_w3", "bad_dtype"])
def test_checkpoint_expert_coverage_before_commit(
    worker_pair, candidate, monkeypatch, operation, fault,
):
    peer, worker, layers, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    layer = layers[0]
    ep = layer.moe_config.moe_parallel_config.ep_size > 1
    local = [1, 3] if ep else [0, 1]
    records = [(i, shard) for i in range(4 if ep else 2) for shard in ("w1", "w2", "w3")]
    if fault in ("w1", "w2", "w3"):
        records.remove((local[-1], fault))
    if fault == "duplicate":
        records[-1] = (local[-1], "w1")
    owners = {
        name: torch.nn.Parameter(torch.zeros(2, rows, 4), requires_grad=False)
        for name, rows in (("w13_weight", 8), ("w2_weight", 4))
    }
    for owner in owners.values():
        owner.weight_loader = lambda param, *a, **kw: param.fill_(42)
    info = SimpleNamespace(
        kernel_tensors=(owners, {}),
        load_numel=95 if fault == "short" else 96, load_numel_total=96,
        loaded_weights=[
            ("w2_weight" if shard == "w2" else "w13_weight",
             SimpleNamespace(arguments={"expert_id": expert, "shard_id": shard,
                                        "loaded_weight": _raw_projection(shard, ep, fault)}))
            for expert, shard in records
        ],
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload.layerwise",
                        SimpleNamespace(get_layerwise_info=lambda _: info))
    layer.w13_weight = torch.nn.Parameter(torch.empty(2, 8, 4, device="meta"))
    layer.w2_weight = torch.nn.Parameter(torch.empty(2, 4, 4, device="meta"))

    def process(rank):
        if rank is worker and fault != "absent":
            layer.w13_weight = torch.nn.Parameter(torch.ones(2, 8, 4, dtype=torch.bfloat16))
            layer.w2_weight = torch.nn.Parameter(torch.ones(2, 4, 4, dtype=torch.bfloat16))
            candidate.m3.convert(layer.w13_weight, layer.w2_weight)

    base = type(worker).__base__
    if operation == "reload":
        monkeypatch.setattr(base, "reload_weights", process)
        first, last = run("reload_weights")
    elif operation == "receive":
        # An unpacked NCCL update can convert a local layer before the
        # trainer has sent all tensors in this RPC.
        broadcast = Barrier(2, timeout=3)
        received = [0, 0]

        def receive(rank, info):
            for index in range(12):
                broadcast.wait()
                received[rank.rank] += 1
                if index == 8:
                    process(rank)

        monkeypatch.setattr(base, "update_weights", receive)
        assert run("_start_weight_update") == [None, None]
        first, last = run("update_weights", {})
        assert received == [12, 12]
        if fault in (None, "absent"):
            assert first is last is None
            first, last = run("finish_weight_update")
        else:
            assert all(rank._m3_transfer_failed for rank in (peer, worker))
            assert "update incomplete" in str(run("update_weights", {})[-1])
            assert "update incomplete" in str(run("finish_weight_update")[-1])
            assert received == [12, 12]
    else:
        monkeypatch.setattr(base, "finish_weight_update", process)
        assert run("_start_weight_update") == [None, None]
        first, last = run("finish_weight_update")
    assert first is None
    if fault is None:
        assert last is None
        assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"
        # Once this layer finishes, Core routes subsequent tensors directly
        # to these owners. Remote experts are still legal after local packing.
        for name, owner in owners.items():
            shard = "w2" if name == "w2_weight" else "w1"
            value = _raw_projection(shard, ep, None)
            if ep:
                assert owner.weight_loader(owner, value, name, shard, 0, True) is False
                assert owner.weight_loader(owner, value, name, shard, 0) is None
            with pytest.raises(RuntimeError, match="already packed"):
                owner.weight_loader(owner, value, name, shard, local[0], True)
            assert not owner.count_nonzero()
    else:
        assert isinstance(last, RuntimeError) and "expert" in str(last)
        for rank in (peer, worker):
            with pytest.raises(RuntimeError, match="update incomplete"):
                rank.execute_model(None)
        assert "update incomplete" in str(run("save_tensorized_model", {})[-1])


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("fail_at", [1, 2])
@pytest.mark.parametrize("failed", [0, 1])
def test_receive_drains_after_early_loader_error(
    worker_pair, monkeypatch, failed, fail_at, draft,
):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    broadcast = Barrier(2, timeout=3)
    calls = [0, 0]
    received = [0, 0]

    class Model(torch.nn.Module):
        def __init__(self, rank):
            super().__init__()
            self.rank = rank

        def load_weights(self, weights):
            calls[self.rank] += 1
            if self.rank == failed and calls[self.rank] == fail_at:
                # Only the owner attempts the incompatible copy.
                torch.empty(4, 4, device="meta").copy_(weights[0][1])
            return set()

    def receive(rank, info):
        for width in (5, 5, 4):
            broadcast.wait()
            received[rank.rank] += 1
            rank.weight_transfer_engine.model.load_weights([("w1", torch.empty(4, width))])

    monkeypatch.setattr(type(worker).__base__, "update_weights", receive)
    for rank in (peer, worker):
        rank.weight_transfer_engine.model = Model(rank.rank)
    # Instance overrides and class methods must both survive a failed RPC.
    override = peer.weight_transfer_engine.model.load_weights
    peer.weight_transfer_engine.model.load_weights = override
    assert run("_start_weight_update", draft) == [None, None]
    for rank in (peer, worker):
        assert (rank._m3_expert_reload is None) == draft
    first, last = run("update_weights", {})
    assert first is None and isinstance(last, RuntimeError)
    assert received == [3, 3]
    assert calls[failed] == fail_at and calls[1 - failed] == 3
    assert peer.weight_transfer_engine.model.load_weights is override
    assert "load_weights" not in vars(worker.weight_transfer_engine.model)
    for rank in (peer, worker):
        assert rank._m3_transfer_failed
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)


def test_unsupported_draft_does_not_block_inference(worker_pair):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    peer.weight_transfer_engine.supports_draft_weight_update = False
    first, last = run("_start_weight_update", True)
    assert first is None and "another rank" in str(last)
    assert not peer._weight_update_active and not worker._weight_update_active
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("m3_worker", ["tp"], indirect=True)
def test_tp_update_blocks_partial_shards_until_complete(m3_worker, monkeypatch):
    worker, layers = m3_worker
    worker.rank = 0
    assert worker._m3_aiter_loaded and not worker._m3_ep_loaded
    assert worker.save_sharded_state("unused")["0.w13_weight"].count_nonzero() == 0
    worker._start_weight_update()
    worker.update_weights({})
    layers[0].w13_weight.fill_(100)
    with pytest.raises(RuntimeError, match="update incomplete"):
        worker.save_sharded_state("unused")
    with pytest.raises(ValueError, match="Receive failed"):
        worker.update_weights({"fail_rank": 0})
    assert not worker._weight_update_active
    for call in (lambda: worker.save_sharded_state("unused"),
                 lambda: worker.execute_model(None), worker.finish_weight_update):
        with pytest.raises(RuntimeError, match="update incomplete"):
            call()
    original = type(worker).__base__.load_model

    def restore(self, **kwargs):
        original(self, **kwargs)
        for layer in layers:
            layer.w13_weight.zero_()

    monkeypatch.setattr(type(worker).__base__, "load_model", restore)
    worker.load_model()
    assert worker.save_sharded_state("unused")["0.w13_weight"].count_nonzero() == 0
    worker._start_weight_update()
    worker.update_weights({})
    for layer in layers:
        layer.w13_weight.fill_(50)
    worker.finish_weight_update()
    saved = worker.save_sharded_state("unused")
    assert all((value == 50).all() for value in saved.values())
    assert worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("m3_worker", ["tp"], indirect=True)
def test_tp_rejects_config_change_before_writing(m3_worker):
    worker, _ = m3_worker
    config = worker.vllm_config.model_config.hf_config
    config.model_type = "other"
    with pytest.raises(RuntimeError, match="loaded model"):
        worker._start_weight_update()
    assert not worker._weight_update_active
    assert worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("m3_worker", ["tp"], indirect=True)
@pytest.mark.parametrize("failed", [0, 1])
def test_tp_receive_failure_blocks_peer_until_full_reload(worker_pair, failed):
    peer, worker, _, run = worker_pair
    worker.vllm_config.parallel_config.enable_fault_tolerance = False
    assert run("_start_weight_update") == [None, None]
    first, last = run("update_weights", {"fail_rank": failed})
    assert first is None and last is not None
    first, last = run("save_sharded_state", "unused")
    assert first is None and "update incomplete" in str(last)
    for rank in (peer, worker):
        with pytest.raises(RuntimeError, match="update incomplete"):
            rank.execute_model(None)
    assert run("load_model") == [None, None]
    assert all(not rank._weight_update_active for rank in (peer, worker))
    assert peer.execute_model(None) == worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
def test_tensorizer_export_is_rejected_for_m3_aiter(candidate, m3_worker):
    worker, layers = m3_worker
    model = torch.nn.ModuleList(layers)
    worker.model_runner = SimpleNamespace(model=model, get_model=lambda: model)
    with pytest.raises(RuntimeError, match="does not support Tensorizer"):
        worker.save_tensorized_model({})


@pytest.mark.parametrize("ep", [False, True])
def test_m3_sharded_state_round_trip_keeps_runtime_w13(candidate, m3_worker, ep):
    worker, layers = m3_worker
    model = torch.nn.ModuleList(layers)
    worker.model_runner = SimpleNamespace(model=model, get_model=lambda: model)
    worker.vllm_config.parallel_config.enable_expert_parallel = ep
    candidate.moe.moe_parallel_config.use_ep = ep
    candidate.moe.moe_parallel_config.ep_size = 2 if ep else 1
    w13 = torch.arange(64, dtype=torch.bfloat16).reshape(2, 8, 4)
    w2 = torch.arange(32, dtype=torch.bfloat16).reshape(2, 4, 4)
    runtime, down = candidate.provider.convert_weights(candidate.moe, w13, w2)
    layers[0].w13_weight = torch.nn.Parameter(runtime)
    model.tied = layers[0].w13_weight
    layers[0].w2_weight = torch.nn.Parameter(down)
    # Another provider in the same model must keep the Core layout.
    layers[1].quant_method.moe_kernel.fused_experts = object()
    layers[1].w13_weight = torch.nn.Parameter(w13.clone())
    worker.load_model()
    live = runtime.clone()
    # Configuration replacement does not change the loaded weights' layout.
    worker.vllm_config.model_config.hf_config.model_type = "other"
    saved = worker.save_sharded_state("unused")
    assert torch.equal(saved["0.w13_weight"], w13)
    assert saved["tied"] is saved["0.w13_weight"]
    assert torch.equal(saved["1.w13_weight"], w13)
    assert torch.equal(saved["0.w2_weight"], w2)
    assert saved["0.w13_weight"].data_ptr() != runtime.data_ptr()
    assert model[0].w13_weight.data_ptr() == runtime.data_ptr()
    assert torch.equal(model.state_dict()["0.w13_weight"], live)
    worker.vllm_config.model_config.hf_config.model_type = "minimax_m3_vl"
    restored, restored_down = candidate.provider.convert_weights(
        candidate.moe, saved["0.w13_weight"], saved["0.w2_weight"],
    )
    assert torch.equal(restored, live) and torch.equal(restored_down, down)


@pytest.mark.parametrize("backend,model_type", [
    ("triton", "minimax_m3_vl"), ("aiter", "other"),
])
def test_other_sharded_state_uses_core_layout(m3_worker, backend, model_type):
    worker, layers = m3_worker
    worker.vllm_config.kernel_config.moe_backend = backend
    worker.vllm_config.model_config.hf_config.model_type = model_type
    model = layers[0]
    model.w13_weight = torch.nn.Parameter(torch.arange(64, dtype=torch.bfloat16).view(2, 8, 4))
    worker.model_runner = SimpleNamespace(model=model, get_model=lambda: model)
    worker.load_model()
    saved = worker.save_sharded_state("unused")
    assert saved["w13_weight"].data_ptr() == model.w13_weight.data_ptr()


def test_failed_sharded_save_does_not_leave_a_hook(m3_worker, monkeypatch):
    worker, layers = m3_worker
    model = layers[0]
    model.w13_weight = torch.nn.Parameter(torch.arange(64, dtype=torch.bfloat16).view(2, 8, 4))
    worker.model_runner = SimpleNamespace(model=model, get_model=lambda: model)

    def fail(self, path, pattern, max_size):
        assert (path, pattern, max_size) == ("unused", "part-{part}", 128)
        assert not torch.equal(model.state_dict()["w13_weight"], model.w13_weight)
        raise OSError("disk full")

    monkeypatch.setattr(type(worker).__base__, "save_sharded_state", fail)
    with pytest.raises(OSError, match="disk full"):
        worker.save_sharded_state("unused", pattern="part-{part}", max_size=128)
    assert model.state_dict()["w13_weight"].data_ptr() == model.w13_weight.data_ptr()


def test_draft_update_leaves_target_maps_untouched(candidate, m3_worker):
    worker, layers = m3_worker
    snapshot = candidate.m3._LAYER_MAPS[layers[0]]
    layers[0].expert_placement_strategy = "linear"
    with torch.inference_mode():
        layers[0].expert_map.copy_(torch.tensor([-1, -1, 0, 1]))
    worker._start_weight_update(is_draft=True)
    worker.finish_weight_update()
    assert snapshot.tolist() == [-1, 0, -1, 1]
    worker._start_weight_update()
    worker.finish_weight_update()
    assert snapshot.tolist() == [-1, -1, 0, 1]
    assert worker.execute_model(None) == "dispatched"


@pytest.mark.parametrize("field", ["model_type", "architectures"])
def test_live_model_takes_precedence_over_worker_scope(candidate, field):
    c = candidate
    assert c.provider.supports_config(c.moe) == (True, None)
    assert not c.provider.consumes_expert_mask(c.moe)
    setattr(c.config.model_config.hf_config, field, "other")
    assert not c.provider.supports_config(c.moe)[0]
    assert c.provider.consumes_expert_mask(c.moe)
    c.context.current = None
    assert c.provider.supports_config(c.moe) == (True, None)


@pytest.mark.parametrize("owner,field,value", [
    ("provider", "architecture", "gfx942"), ("envs", "VLLM_MOE_SKIP_PADDING", True),
    ("moe", "apply_router_weight_on_input", True), ("moe", "intermediate_pad", 1),
    ("moe", "is_lora_enabled", True), ("moe", "activation_situ_beta", 1.),
    ("moe", "in_dtype", torch.float16), ("moe", "moe_backend", "auto"),
    ("parallel", "enable_eplb", True), ("parallel", "dp_size", 2),
])
def test_m3_uses_common_admission_guards(candidate, owner, field, value):
    candidate.parallel = candidate.moe.moe_parallel_config
    setattr(getattr(candidate, owner), field, value)
    supported, reason = candidate.provider.supports_config(candidate.moe)
    assert not supported and reason


@pytest.fixture
def inputs(candidate):
    x = torch.ones(1, 4, dtype=torch.bfloat16)
    return dict(
        moe_config=candidate.moe,
        quant_config=SimpleNamespace(
            w1_scale=None, w2_scale=None, w1_bias=None, w2_bias=None,
            gemm1_alpha=1.702, gemm1_beta=1., gemm1_clamp_limit=7.,
        ),
        output=torch.empty_like(x), hidden_states=x,
        w1=torch.arange(64, dtype=x.dtype).reshape(2, 8, 4),
        w2=torch.ones(2, 4, 4, dtype=x.dtype),
        topk_weights=torch.ones(1, 2), topk_ids=torch.tensor([[1, 0]]),
        activation=candidate.moe.activation, global_num_experts=4,
        expert_map=torch.tensor([-1, 0, -1, 1]), a1q_scale=None, a2_scale=None,
        workspace13=None, workspace2=None, expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )


def test_m3_raw_conversion_and_apply(candidate, inputs):
    provider = candidate.provider
    first, second = provider.convert_weights(
        candidate.moe, inputs["w1"], inputs["w2"].transpose(1, 2),
    )
    assert first.is_contiguous() and second.is_contiguous()
    assert torch.equal(first[:, 0::2], inputs["w1"][:, :4])
    assert torch.equal(first[:, 1::2], inputs["w1"][:, 4:])
    inputs.update(w1=first, w2=second)
    assert provider.apply(**inputs) is inputs["output"]
    assert candidate.calls[-1][1].tolist() == [[1, 0]]
    with pytest.raises(ValueError, match="BF16"):
        provider.convert_weights(candidate.moe, first.half(), second.half())


@pytest.mark.parametrize("change,exception", [
    ({"apply_router_weight_on_input": True}, NotImplementedError),
    ({"activation": "silu"}, NotImplementedError),
    ({"a1q_scale": torch.ones(1)}, NotImplementedError),
    ({"expert_tokens_meta": object()}, NotImplementedError),
    ({"expert_map": None, "global_num_experts": -1}, ValueError),
    ({"global_num_experts": 5}, ValueError),
    ({"topk_ids": torch.ones(1, 2)}, ValueError),
    ({"topk_ids": torch.zeros(1, 1, dtype=torch.int32)}, ValueError),
    ({"w2": torch.ones(2, 4, 3, dtype=torch.bfloat16)}, ValueError),
    ({"output": torch.ones(1, 4)}, ValueError),
])
def test_m3_rejects_invalid_apply_before_dispatch(candidate, inputs, change, exception):
    inputs.update(change)
    with pytest.raises(exception):
        candidate.provider.apply(**inputs)
    assert not candidate.calls


@pytest.mark.parametrize("field,value", [
    ("w1_bias", torch.ones(1)), ("w2_scale", torch.ones(1)),
    ("gemm1_alpha", 2.), ("gemm1_beta", 0.), ("gemm1_clamp_limit", 6.),
])
def test_m3_refuses_unsupported_quant_config(candidate, inputs, field, value):
    setattr(inputs["quant_config"], field, value)
    with pytest.raises(NotImplementedError):
        candidate.provider.apply(**inputs)
    assert not candidate.calls


def test_m3_rejects_shuffled_weights_at_apply(candidate, inputs):
    class ShuffledWeight(torch.Tensor):
        is_shuffled = True

    inputs["w1"] = inputs["w1"].as_subclass(ShuffledWeight)
    with pytest.raises(ValueError, match="raw weight layout"):
        candidate.provider.apply(**inputs)
    assert not candidate.calls


def test_m3_disable_rejects_startup_conversion_and_publication(candidate, inputs, monkeypatch):
    from hcu_adapter.infra.kill_switch import SWITCHES

    c = candidate
    assert c.m3.OP == "vllm_minimax_m3_aiter" and c.m3.OP in SWITCHES
    monkeypatch.setenv("HCU_DISABLE_OPS", "aiter_ar, VLLM_MINIMAX_M3_AITER")
    monkeypatch.setattr(c.m3, "_OP", None)
    monkeypatch.setattr(c.m3, "convert", lambda *_: pytest.fail("W13 interleaved"))
    with pytest.raises(RuntimeError, match="--moe-backend triton"):
        c.m3.configure(c.config)
    supported, reason = c.provider.supports_config(c.moe)
    assert not supported and "vllm_minimax_m3_aiter" in reason
    with pytest.raises(ValueError, match="--moe-backend triton"):
        c.provider.convert_weights(c.moe, inputs["w1"], inputs["w2"])
    with pytest.raises(RuntimeError, match="--moe-backend triton"):
        c.m3.prepare()
    assert c.m3._OP is None and not c.calls
    c.context.current = None
    assert not c.m3.scoped()


def test_m3_disable_is_independent_of_sparse_decode_and_other_aiter(candidate, monkeypatch):
    from hcu_adapter.bridges import vllm_moe_aiter as provider

    c = candidate
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_minimax_m3_sparse_decode")
    c.m3.configure(c.config)
    assert c.provider.supports_config(c.moe) == (True, None)
    monkeypatch.setenv("HCU_DISABLE_OPS", c.m3.OP)
    c.config.kernel_config.moe_backend = "triton"
    c.m3.configure(c.config)
    c.config.model_config.hf_config.model_type = "other"
    c.config.kernel_config.moe_backend = "aiter"
    c.m3.configure(c.config)
    assert not c.m3.scoped()
    assert c.provider.consumes_expert_mask(c.moe)

    # The non-M3 EP4 path still needs the Core mask with an extra sentinel.
    monkeypatch.setitem(sys.modules, "vllm._aiter_ops", SimpleNamespace(
        rocm_aiter_ops=SimpleNamespace(is_fused_moe_enabled=lambda: True),
    ))
    queries = []
    monkeypatch.setattr(provider, "_raw_layout_support",
                        lambda *args: queries.append(args) or (True, None))
    c.moe.moe_parallel_config.ep_size = 4
    c.moe.moe_parallel_config.sp_size = 1
    ep4 = SimpleNamespace(**(vars(c.moe) | dict(
        activation="silu", swiglu_alpha=None, swiglu_beta=None, swiglu_limit=None,
        num_experts=128, num_logical_experts=128, num_local_experts=32, experts_per_token=8,
        hidden_dim=4096, hidden_dim_unpadded=4096, intermediate_size_per_partition=1536,
        intermediate_size_per_partition_unpadded=1536,
    )))
    assert c.provider.consumes_expert_mask(ep4)
    assert c.provider.supports_config(ep4) == (True, None)
    assert queries[0][-1] == 129


@pytest.mark.parametrize("m3_worker", ["tp", "ep"], indirect=True)
@pytest.mark.parametrize("operation", ["reload", "transfer"])
@pytest.mark.parametrize("fault", [None, "disabled", "missing_gate", "missing_bias",
                                   "duplicate_gate", "duplicate_bias", "short"])
def test_checkpoint_router_coverage(m3_worker, candidate, monkeypatch, operation, fault):
    worker, layers = m3_worker
    layer = layers[0]
    layer.w13_weight = torch.nn.Parameter(torch.empty(2, 8, 4, device="meta"))
    layer.w2_weight = torch.nn.Parameter(torch.empty(2, 4, 4, device="meta"))
    # Isolate router coverage from expert shard validation.
    monkeypatch.setattr(candidate.m3, "_validate_expert_shards", lambda *args: None)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.reload.layerwise",
                        SimpleNamespace(get_layerwise_info=lambda _: None))
    model = torch.nn.Module()
    model.experts = layer
    model.gate = torch.nn.Linear(1, 4, bias=False)
    live = model.gate.weight
    meta = torch.nn.Parameter(torch.empty_like(live, device="meta"))
    bias = torch.nn.Parameter(torch.zeros(4)) if fault != "disabled" else None
    model.e_score_correction_bias = bias
    if bias is not None:
        model.alias = torch.nn.Module()
        model.alias.gate = model.gate
        model.alias.e_score_correction_bias = bias

    def copy_weight(param, loaded_weight):
        param.data.copy_(loaded_weight)

    def online_process_loader(param, loaded_weight):
        copy_weight(live, loaded_weight)
        model.gate.weight = live

    live.weight_loader = copy_weight
    meta.weight_loader = online_process_loader
    if bias is not None:
        bias.weight_loader = copy_weight
    worker.model_runner.get_model = lambda: model
    worker.weight_transfer_engine.model = model
    received = []

    def load(name):
        if name == "experts":
            candidate.m3.convert(layer.w13_weight, layer.w2_weight)
        else:
            param = model.gate.weight if name == "gate" else bias
            value = torch.ones_like(param, device="cpu")
            if fault == "short" and name == "gate":
                value = value[:-1]
            param.weight_loader(param, value)

    model.load_weights = load

    def send(rank, names):
        for name in names:
            received.append(name)
            model.load_weights(name)

    first = [] if fault == "missing_gate" else ["gate"]
    if bias is not None and fault != "missing_bias":
        first.append("bias")
    last = ["experts"]
    if fault and fault.startswith("duplicate_"):
        last.insert(0, fault.split("_")[1])

    def reload(rank):
        model.gate.weight = meta
        send(rank, first + last)

    base = type(worker).__base__
    monkeypatch.setattr(base, "update_weights", send)
    monkeypatch.setattr(base, "reload_weights", reload)

    def update():
        if operation == "reload":
            worker.reload_weights()
        else:
            model.gate.weight = meta
            worker._start_weight_update()
            worker.update_weights(first)
            worker.update_weights(last)
            worker.finish_weight_update()

    if fault in (None, "disabled"):
        update()
        assert worker.execute_model(None) == "dispatched"
    else:
        with pytest.raises((RuntimeError, ValueError), match="routing"):
            update()
        with pytest.raises(RuntimeError, match="update incomplete"):
            worker.execute_model(None)
        if operation == "transfer":
            if fault.startswith("duplicate_"):
                assert received == first + last
            with pytest.raises(RuntimeError, match="update incomplete"):
                worker.finish_weight_update()
    assert model.load_weights is load
    assert live.weight_loader is copy_weight
    assert meta.weight_loader is online_process_loader
    if bias is not None:
        assert bias.weight_loader is copy_weight
