# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU binding contracts for both supported upstream INT8 call sites.

Run with HCU_ADAPTER_HOST=none; vendor/custom-op doubles execute no device math.
"""
from types import ModuleType, SimpleNamespace

import pytest
import torch

from hcu_adapter.infra import registry
from hcu_adapter.infra import hcu_config
from hcu_adapter.bridges import vllm as host, vllm_scaled_mm as bridge


def test_master_off_keeps_both_official_call_sites(startup, monkeypatch):
    module, publications = startup
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', ' OFF ')
    hcu_config._STATE['ops']['vllm_scaled_mm'] = 'lightop'
    monkeypatch.setattr(bridge, 'import_module', lambda name: {module.__name__: module}[name])
    assert not bridge.install()
    assert module.TritonInt8ScaledMMLinearKernel().apply_weights(*range(5)) == 'official'
    assert module.TritonFP8ScaledMMLinearKernel().apply_scaled_mm(*range(5)) == 'official'
    assert not publications


@pytest.fixture
def startup(monkeypatch):
    module = ModuleType('vllm.model_executor.kernels.linear.scaled_mm.triton')
    exec('''
def triton_scaled_mm(input, weight, scale_a, scale_b, out_dtype, bias=None):
    return 'official'
class TritonFP8ScaledMMLinearKernel:
    def apply_scaled_mm(self, *args):
        return triton_scaled_mm(*args)
class TritonInt8ScaledMMLinearKernel:
    def apply_weights(self, *args):
        return triton_scaled_mm(*args)
''', module.__dict__)
    def vendor(a, b, scale_a, scale_b, m, n, k, transpose_flag, out_dtype, bias):
        raise AssertionError('CPU tests must not execute vendor math')
    monkeypatch.setattr(bridge, 'import_module', lambda name: {
        module.__name__: module,
        'lightop.gemm_ops': SimpleNamespace(hipblaslt_w8a8_channelwise_gemm=vendor),
    }[name])
    monkeypatch.setattr(host, 'detect_hcu', lambda: host.HcuDetection(True, 'gfx938', 'fixture'))
    monkeypatch.setattr(hcu_config, '_STATE', {'loaded': True, 'path': None,
                         'ops': {}, 'overrides': {}, 'hosts': {}})
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    monkeypatch.setattr(registry, '_RECORDS', {})
    monkeypatch.setattr(registry, '_BOUND', {})
    publications = []
    class Op:
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return 'custom-op'
    def custom_op(*args, **kwargs):
        publications.append(args[0])
        return Op()
    monkeypatch.setattr(torch.library, 'custom_op', custom_op)
    return module, publications


@pytest.mark.parametrize('site', ['v032-direct', 'v033-custom-op'])
@pytest.mark.parametrize('choice', ['auto', 'lightop'])
def test_both_supported_int8_sites_keep_official_methods(startup, site, choice):
    module, publications = startup
    hcu_config._STATE['ops']['vllm_scaled_mm'] = choice
    if site == 'v033-custom-op':
        exec('''
def _int8_scaled_mm_func(*args):
    return triton_scaled_mm(*args)
def apply_weights(self, *args):
    return _int8_scaled_mm_func(*args)
TritonInt8ScaledMMLinearKernel.apply_weights = apply_weights
''', module.__dict__)
    int8_method = module.TritonInt8ScaledMMLinearKernel.apply_weights
    fp8_method = module.TritonFP8ScaledMMLinearKernel.apply_scaled_mm
    assert bridge.install()
    assert module.TritonInt8ScaledMMLinearKernel.apply_weights is int8_method
    assert module.TritonFP8ScaledMMLinearKernel.apply_scaled_mm is fp8_method
    assert module.TritonInt8ScaledMMLinearKernel().apply_weights(*range(5)) == 'custom-op'
    assert module.TritonFP8ScaledMMLinearKernel().apply_scaled_mm(*range(5)) == 'custom-op'
    assert bridge.install() is False
    assert len(publications) == 1


@pytest.mark.parametrize('choice', ['auto', 'lightop'])
def test_unknown_host_site_stays_stock_in_auto_and_refuses_explicit(startup, choice):
    module, publications = startup
    hcu_config._STATE['ops']['vllm_scaled_mm'] = choice
    del module.TritonInt8ScaledMMLinearKernel
    original = module.triton_scaled_mm
    if choice == 'auto':
        assert bridge.install() is False
    else:
        with pytest.raises(host.VllmCompatibilityError, match='call site'):
            bridge.install()
    assert module.triton_scaled_mm is original
    assert registry.get('vllm_scaled_mm') is None
    assert not publications


@pytest.mark.parametrize('explicit_stream', [False, True])
@pytest.mark.parametrize('capturing', [False, True])
@pytest.mark.parametrize('optimized', [False, True])
@pytest.mark.parametrize('dtype', [torch.int8, torch.float8_e4m3fn])
def test_scaled_mm_warmup_and_fallback_use_tensor_device(
        startup, monkeypatch, capturing, optimized, dtype, explicit_stream):
    """CPU ownership doubles, with opposite capture states on the two devices."""
    from contextlib import contextmanager
    from hcu_adapter.kernels import fp8_scaled_mm_cpp, int8_scaled_mm_cpp, scaled_mm_lightop

    module, _ = startup
    original_scales = []

    def official(input, weight, scale_a, scale_b, out_dtype, bias=None):
        original_scales.append((scale_a, scale_b))
        return 'official'

    module.triton_scaled_mm = official
    caller, owner = torch.device('cuda:0'), torch.device('cuda:1')
    state = {'device': caller, 'native_calls': 0}

    @contextmanager
    def device_context(device):
        previous = state['device']
        state['device'] = device
        try:
            yield
        finally:
            state['device'] = previous

    def native(*args, **kwargs):
        assert state['device'] == owner
        state['native_calls'] += 1
        return 'native'

    def tuned(*args):
        assert state['device'] == owner
        return 'optimized' if optimized else None

    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return self.dispatch(*args)

    monkeypatch.setattr(torch.library, 'custom_op', lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, 'device', device_context)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda:
        capturing if state['device'] == owner else not capturing)
    monkeypatch.setattr(torch.cuda, 'default_stream', lambda device: 0)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: int(explicit_stream))
    monkeypatch.setattr(scaled_mm_lightop, 'supported', lambda *args: True)
    monkeypatch.setattr(scaled_mm_lightop, 'scaled_mm', native)
    monkeypatch.setattr(fp8_scaled_mm_cpp, 'try_scaled_mm', tuned)
    monkeypatch.setattr(int8_scaled_mm_cpp, 'try_scaled_mm', tuned)
    assert bridge.install()
    a = SimpleNamespace(device=owner, dtype=dtype, shape=(7, 1024))
    b = SimpleNamespace(shape=(1024, 1024), t=lambda: object())
    sb = torch.arange(2048, dtype=torch.float32).reshape(1024, 2)[:, :1]
    sa = torch.arange(14, dtype=torch.float32).reshape(7, 2)[:, :1]
    if dtype == torch.int8:
        expected = 'optimized' if optimized else 'official'
    elif capturing:
        expected = 'official'
    elif optimized:
        expected = 'optimized'
    elif explicit_stream:
        expected = 'official'
    else:
        expected = 'native'
    for _ in range(2):
        assert module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16) == expected
        assert state['device'] == caller
    assert state['native_calls'] == (2 if expected == 'native' else 0)
    if expected == 'official':
        assert len(original_scales) == 2
        for actual_a, actual_b in original_scales:
            assert actual_a.is_contiguous() and actual_b.is_contiguous()
            assert torch.equal(actual_a, sa)
            assert torch.equal(actual_b, sb)


@pytest.mark.parametrize('rows,has_bias,hip_result,capturing,expected', [
    (1, False, 'hip', False, 'hip'),
    (48, True, 'hip', True, 'hip'),
    (49, False, 'hip', False, 'lt'),
    (16, False, None, False, 'lt'),
    (16, True, None, False, 'official'),
    (0, False, 'hip', False, 'lt'),
    (8, False, None, True, 'lt'),
    (8, False, 'hip', True, 'hip'),
])
def test_native_hip_gemm_admission_keeps_vendor_and_official_fallback(
        startup, monkeypatch, rows, has_bias, hip_result, capturing, expected):
    """Use CPU tensors and provider doubles; never launch vendor/device math."""
    from contextlib import nullcontext
    from unittest.mock import Mock
    from hcu_adapter.kernels import int8_hip_gemm_cpp as int8_hip_gemm, int8_scaled_mm_cpp, scaled_mm_lightop

    module, _ = startup
    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch
        def register_fake(self, fake):
            pass
        def __call__(self, *args):
            return self.dispatch(*args)
    monkeypatch.setattr(torch.library, 'custom_op', lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing)
    monkeypatch.setattr(scaled_mm_lightop, 'supported', lambda *args: True)
    hip = Mock(return_value=hip_result)
    lt = Mock(return_value='lt')
    warmup = Mock(return_value=True)
    monkeypatch.setattr(int8_hip_gemm, 'try_hip_scaled_mm', hip)
    monkeypatch.setattr(int8_hip_gemm, 'warmup', warmup)
    monkeypatch.setattr(int8_scaled_mm_cpp, 'try_scaled_mm', lt)
    assert bridge.install()
    a = torch.zeros((rows, 256), dtype=torch.int8)
    b = torch.zeros((256, 512), dtype=torch.int8)
    bias = torch.zeros(512, dtype=torch.bfloat16) if has_bias else None
    result = module.triton_scaled_mm(a, b, torch.ones(1), torch.ones(1), torch.bfloat16, bias)
    assert result == expected
    admitted = 1 <= rows <= 48
    assert hip.call_count == int(admitted)
    warmup.assert_not_called()
    assert lt.call_count == int(not has_bias and (not admitted or hip_result is None))
    if admitted:
        assert hip.call_args.kwargs['bias'] is bias
        if lt.called:
            assert lt.call_args.args[2] is hip.call_args.args[2]
            assert lt.call_args.args[3] is hip.call_args.args[3]


def test_direct_hip_cold_capture_checks_the_input_device(monkeypatch):
    from contextlib import contextmanager
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip

    owner = torch.device('cuda:1')
    current = torch.device('cuda:0')
    checked = []

    @contextmanager
    def use_device(device):
        nonlocal current
        previous, current = current, device
        try:
            yield
        finally:
            current = previous

    class DeviceTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return owner

    def tensor(shape, dtype):
        return torch.empty(shape, dtype=dtype).as_subclass(DeviceTensor)

    args = (tensor((4, 512), torch.int8), tensor((512, 512), torch.int8),
            tensor(4, torch.float32), tensor(512, torch.float32))
    monkeypatch.delenv('HCU_INT8_HIP_GEMM', raising=False)
    monkeypatch.setattr(hip, '_device_supported', lambda _: True)
    monkeypatch.setattr(hip, '_LIB_CACHE', None)
    monkeypatch.setattr(hip, '_BUILD_FAILED', False)
    monkeypatch.setattr(hip, '_cache_dir', lambda: pytest.fail('cold load during capture'))
    monkeypatch.setattr(torch.cuda, 'device', use_device)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing',
                        lambda: checked.append(current) or current == owner)
    assert hip.try_hip_scaled_mm(*args) is None
    assert checked == [owner]
    assert current == torch.device('cuda:0')


@pytest.fixture
def cold_hip(monkeypatch, tmp_path):
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip

    monkeypatch.delenv('HCU_INT8_HIP_GEMM', raising=False)
    monkeypatch.setattr(hip, '_LIB_CACHE', None)
    monkeypatch.setattr(hip, '_BUILD_FAILED', False)
    monkeypatch.setattr(hip, '_cache_dir', lambda: tmp_path)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    return hip


@pytest.mark.parametrize('query_error', [False, True])
def test_hip_cold_capture_precedes_source_access(cold_hip, monkeypatch, query_error):
    from unittest.mock import Mock

    def capturing():
        if query_error:
            raise RuntimeError('capture query failed')
        return True

    source = Mock()
    source.is_file.return_value = True
    source.read_bytes.return_value = b'source'
    monkeypatch.setattr(cold_hip, '_HIP_SOURCE_PATH', source)
    monkeypatch.setattr(cold_hip, '_find_hipcc', lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', capturing)
    if query_error:
        with pytest.raises(RuntimeError, match='capture query failed'):
            cold_hip.warmup()
    else:
        assert not cold_hip.warmup()
    assert not source.mock_calls
    assert not cold_hip._BUILD_FAILED


@pytest.mark.parametrize('has_entry', [False, True])
def test_hip_compiler_only_warmup_checks_cached_entry_point(
        cold_hip, monkeypatch, tmp_path, has_entry):
    import hashlib
    from unittest.mock import Mock

    digest = hashlib.sha256(cold_hip._HIP_SOURCE_PATH.read_bytes()).hexdigest()[:16]
    (tmp_path / f'int8_hip_gemm_{digest}.so').touch()
    library = SimpleNamespace(hcu_int8_hip_run=Mock()) if has_entry else object()
    monkeypatch.setattr(cold_hip.ctypes, 'CDLL', lambda path: library)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing',
                        Mock(side_effect=RuntimeError('no GPU')))
    assert cold_hip.warmup() is has_entry
    assert cold_hip._BUILD_FAILED is not has_entry
    assert cold_hip._LIB_CACHE is (library if has_entry else None)


def test_hip_cold_inaccessible_cache(cold_hip, monkeypatch, tmp_path):
    # An unsearchable directory can deny both opening the lock and cleanup.
    class InaccessiblePath(type(tmp_path)):
        def open(self, *args, **kwargs):
            raise PermissionError('cache inaccessible')

        def unlink(self, **kwargs):
            raise PermissionError('cache inaccessible')

    monkeypatch.setattr(cold_hip, '_cache_dir', lambda: InaccessiblePath(tmp_path))
    assert not cold_hip.warmup()
    assert cold_hip._BUILD_FAILED and cold_hip._LIB_CACHE is None


def test_hip_cold_missing_home_is_a_cached_miss(monkeypatch):
    from unittest.mock import Mock
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip

    monkeypatch.delenv('HCU_INT8_HIP_GEMM', raising=False)
    monkeypatch.delenv('HCU_INT8_HIP_CACHE_DIR', raising=False)
    monkeypatch.setattr(hip, '_LIB_CACHE', None)
    monkeypatch.setattr(hip, '_BUILD_FAILED', False)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    home = Mock(side_effect=RuntimeError('Could not determine home directory.'))
    monkeypatch.setattr(hip.Path, 'home', home)
    assert not hip.warmup() and not hip.warmup()
    assert hip._BUILD_FAILED and hip._LIB_CACHE is None
    home.assert_called_once_with()


@pytest.mark.parametrize('which', [
    'rows', 'columns', 'both', 'negative', 'single_row', 'single_column', 'single_k', 'scalar',
])
def test_int8_biased_cold_fallback_uses_logical_scales(startup, monkeypatch, which):
    from contextlib import nullcontext
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip, scaled_mm_lightop

    module, _ = startup
    capturing = False
    calls = []

    def op(name, fn, **kwargs):
        fn.register_fake = lambda fake: None
        return fn

    def compute(a, b, sa, sb, dtype, bias):
        return ((a.float() @ b.float()) * sa.view(-1, 1) * sb.view(1, -1) + bias).to(dtype)

    def native(a, weight, sa, sb, bias):
        calls.append('hip')
        if torch.cuda.is_current_stream_capturing() or min(weight.shape) < 512:
            return None
        return compute(a, weight.t(), sa, sb, torch.bfloat16, bias)

    def original(input, weight, scale_a, scale_b, out_dtype, bias=None):
        calls.append('triton')
        assert input.stride() == (input.shape[1], 1)
        assert weight.stride() == (1, weight.shape[0])
        # Triton reads physical elements at unit stride from each scale pointer.
        def dense(scale):
            assert not scale.is_neg()
            return scale.as_strided((scale.numel(),), (1,))
        return compute(input, weight, dense(scale_a), dense(scale_b), out_dtype, bias)

    module.triton_scaled_mm = original
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: capturing)
    monkeypatch.setattr(scaled_mm_lightop, 'supported', lambda *a: True)
    monkeypatch.setattr(hip, 'try_hip_scaled_mm', native)
    monkeypatch.setattr(torch.library, 'custom_op', op)
    assert bridge.install()
    a = torch.ones(2, 512, dtype=torch.int8)
    b = torch.ones(512, 512, dtype=torch.int8).t()
    bias = torch.zeros(512, dtype=torch.bfloat16)
    sa = torch.tensor([[1., 99.], [2., 99.]])[:, :1]
    sb = torch.tensor([[1., 99.], [3., 99.]]).repeat(256, 1)[:, :1]
    if which == 'single_row':
        a = a[0].as_strided((1, 512), (0, 1))
        assert a.is_contiguous() and a.stride(0) == 0
        sa = sa[:1]
    elif which == 'single_column':
        b[:, 1].fill_(2)
        b = b[:, 1].as_strided((512, 1), (1, 0))
        sb, bias = sb[:1], bias[:1]
    elif which == 'single_k':
        a = a[0, :2].as_strided((2, 1), (1, 0))
        b = b[:, 0].as_strided((1, 512), (0, 1))
    elif which == 'scalar':
        a = a.as_strided((1, 1), (0, 0))
        b = b.as_strided((1, 1), (0, 0))
        sa, sb, bias = sa[:1], sb[:1], bias[:1]
    elif which == 'rows':
        sb = sb.contiguous()
    elif which == 'columns':
        sa = sa.contiguous()
    elif which == 'negative':
        sa = torch._neg_view(sa.contiguous())
        sb = torch._neg_view(sb)
    expected = compute(a, b, sa, sb, torch.bfloat16, bias)
    for capturing in (True, False):
        actual = module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16, bias)
        assert torch.equal(actual, expected), (actual[:2, :2], expected[:2, :2])
    expected_calls = ['hip', 'triton', 'hip']
    if min(b.shape) < 512:
        expected_calls.append('triton')
    assert calls == expected_calls


def test_v036_int8_preserves_zero_point_semantics(startup):
    module, _ = startup
    exec("""
def triton_scaled_mm(input, weight, scale_a, scale_b, out_dtype, bias=None,
                     azp_adj=None, azp=None):
    return (azp_adj, azp)
def _int8_scaled_mm_func(*args, **kwargs):
    return triton_scaled_mm(*args, **kwargs)
""", module.__dict__)
    assert bridge.install()
    call = module._int8_scaled_mm_func
    args = (None,) * 6
    assert call(*args, azp_adj=None, azp=None) == 'custom-op'
    assert call(*args, None, None) == 'custom-op'
    assert call(*args, azp_adj=12, azp=None) == (12, None)
    assert call(*args, None, 4) == (None, 4)
    with pytest.raises(TypeError):
        call(*args, None, azp_adj=None)
    with pytest.raises(TypeError):
        call(*args, unknown=None)


def test_v036_zero_points_follow_tuning_parameters():
    params = ("block_size_m", "block_size_n", "block_size_k", "use_heuristic",
              "use_td", "azp_adj", "azp")
    empty = dict(azp_adj=None, azp=None)
    assert not bridge.requires_native_scaled_mm(params, (), empty)
    assert bridge.requires_native_scaled_mm(params, (None,), empty)
    assert bridge.requires_native_scaled_mm(params, (), dict(use_td=None))
    assert bridge.requires_native_scaled_mm(params, (), dict(azp_adj=torch.tensor(0)))


@pytest.mark.parametrize("invariant,master,initial,loaded,expected", [
    (False, "1", None, False, None),
    (False, "1", "1", False, "1"),
    (True, "1", None, False, "1"),
    (True, "1", "0", False, "0"),
    (True, "0", None, False, None),
    (True, "1", None, True, None),
])
def test_fa_import_policy(startup, monkeypatch, invariant, master, initial, loaded, expected):
    import sys
    from hcu_adapter.bridges import vllm_batch_invariant as bi

    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=invariant)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    interface = "flash_attn.flash_attn_interface"
    monkeypatch.delitem(sys.modules, interface, raising=False)
    if loaded:
        monkeypatch.setitem(sys.modules, interface, SimpleNamespace(FA_BATCH_INVARIANCE_ENABLE=False))
    name = "FA_BATCH_INVARIANCE_ENABLE"
    environment = {} if initial is None else {name: initial}
    monkeypatch.setattr(bi, "os", SimpleNamespace(environ=environment))
    bi.prepare_flash_attention()
    bi.prepare_flash_attention()
    assert environment.get(name) == expected


def test_invariant_kill_switch_leaves_fa_import_policy_untouched(startup, monkeypatch):
    import sys
    from hcu_adapter.bridges import vllm_batch_invariant as bi

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=SimpleNamespace(VLLM_BATCH_INVARIANT=True)))
    monkeypatch.delitem(sys.modules, "flash_attn.flash_attn_interface", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_batch_invariant")
    monkeypatch.delenv("FA_BATCH_INVARIANCE_ENABLE", raising=False)
    bi.prepare_flash_attention()
    assert "FA_BATCH_INVARIANCE_ENABLE" not in bi.os.environ


@pytest.mark.parametrize("arch", sorted(host.SUPPORTED_HCU_ARCHES))
@pytest.mark.parametrize("master", ("0", "1"))
def test_batch_invariant_stages_preserve_upstream_tuning(monkeypatch, arch, master):
    import sys
    from hcu_adapter.bridges import vllm_batch_invariant as bi

    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    native = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "vllm.model_executor.determinism",
                        SimpleNamespace(batch_invariant=native))
    monkeypatch.setattr(host, "detect_hcu", lambda: host.HcuDetection(True, arch, "fixture"))
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    assert not bi.install()
    envs.VLLM_BATCH_INVARIANT = True
    assert not bi.install()  # An upstream version without this selector.

    fallback = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
                    GROUP_SIZE_M=8, num_stages=3, num_warps=8)
    tuned = fallback.copy()

    def select(M, N, K, dtype, default):
        return tuned if N == 256 else default

    native._get_matmul_config = select
    assert not bi.install()  # No device limit helper.
    native.get_max_shared_memory_bytes = lambda: 65536
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_batch_invariant")
    assert not bi.install()
    monkeypatch.delenv("HCU_DISABLE_OPS")
    monkeypatch.setattr(host, "detect_hcu", lambda: host.HcuDetection(False, None, "fixture"))
    assert not bi.install()
    assert native._get_matmul_config is select

    monkeypatch.setattr(host, "detect_hcu", lambda: host.HcuDetection(True, arch, "fixture"))
    assert bi.install()
    assert not bi.install()
    choose = native._get_matmul_config
    for dtype in (torch.bfloat16, torch.float16):
        for rows in (1, 5, 8, 129):
            assert choose(rows, 512, 4096, dtype, fallback) == dict(fallback, num_stages=2)
            assert choose(rows, 256, 4096, dtype, fallback) is tuned
        for field in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_stages"):
            changed = dict(fallback, **{field: fallback[field] // 2})
            assert choose(5, 512, 4096, dtype, changed) is changed
    assert choose(1, 512, 4096, torch.float32, fallback) is fallback
    fp32 = dict(fallback, BLOCK_SIZE_K=32)
    narrow = dict(fp32, BLOCK_SIZE_N=32, num_stages=2)
    assert choose(129, 384, 256, torch.float32, fp32) == dict(fp32, num_stages=1)
    assert choose(129, 1, 256, torch.float32, narrow) is narrow
    assert choose(129, 384, 256, torch.bfloat16, fp32) is fp32
    native.get_max_shared_memory_bytes = lambda: 131072
    assert choose(1, 512, 4096, torch.bfloat16, fallback) is fallback
    assert choose(129, 384, 256, torch.float32, fp32) is fp32
    native.get_max_shared_memory_bytes = lambda: 0
    assert choose(1, 512, 4096, torch.bfloat16, fallback) is fallback
    assert fallback == tuned and fallback["num_stages"] == 3


def test_invariant_limit_is_resolved_outside_the_full_graph(monkeypatch):
    import sys
    from hcu_adapter.bridges import vllm_batch_invariant as bi

    # Mirror Core's scalar-only custom op. Dynamo may evaluate the Python
    # wrapper during tracing, but the native op must not become an FX node.
    lib = torch.library.Library("hcu_test_invariant", "FRAGMENT")
    lib.define("device_limit(int device) -> int")
    lib.impl("device_limit", lambda device: 65536, "CompositeExplicitAutograd")

    def device_limit():
        return torch.ops.hcu_test_invariant.device_limit(0)

    native = SimpleNamespace(_get_matmul_config=lambda m, n, k, dtype, default: default,
                             get_max_shared_memory_bytes=device_limit)
    envs = SimpleNamespace(VLLM_BATCH_INVARIANT=True)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(envs=envs))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.determinism",
                        SimpleNamespace(batch_invariant=native))
    monkeypatch.setattr(host, "detect_hcu", lambda: host.HcuDetection(True, "gfx936", "fixture"))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    assert bi.install()

    graphs = []

    def capture(gm, example_inputs):
        graphs.append(gm.graph)
        return gm.forward

    @torch.compile(backend=capture, fullgraph=True)
    def run(x):
        default = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, num_stages=3)
        cfg = native._get_matmul_config(1, 512, 4096, x.dtype, default)
        return x * cfg["num_stages"]

    x = torch.ones(2, dtype=torch.bfloat16)
    assert torch.equal(run(x), x * 2)
    assert torch.equal(run(x + 1), (x + 1) * 2)
    assert graphs
    op = torch.ops.hcu_test_invariant.device_limit
    for graph in graphs:
        assert all(node.target not in (op, op.default) for node in graph.nodes)


def test_empty_linear_restores_width_and_keeps_upstream_paths(startup, monkeypatch):
    from hcu_adapter.bridges import vllm_empty_linear as empty

    class Packed:
        def __init__(self, x):
            self.x = x
            self.orig_shape = x.shape

        def flatten(self):
            return Packed(self.x.view(-1, self.x.shape[-1]))

    def native(fn, x):
        if x.ndim <= 2 or not x.is_contiguous():
            return fn(x)
        return fn(x.view(-1, x.shape[-1])).view(*x.shape[:-1], -1)

    linear = SimpleNamespace(apply_flattened=native, QuantizedActivation=Packed)
    monkeypatch.setattr(empty, "import_module", lambda _: linear)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not empty.install()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_empty_linear")
    assert not empty.install()
    assert linear.apply_flattened is native
    monkeypatch.delenv("HCU_DISABLE_OPS")
    assert empty.install()
    assert not empty.install()
    calls = []

    def project(x):
        x = x.x if isinstance(x, Packed) else x
        calls.append(x.shape)
        return x.new_empty((x.size(0), 7))

    for shape in [(0, 3, 5), (2, 0, 5), (2, 0, 4, 5)]:
        x = torch.empty(shape)
        for arg in (x, Packed(x)):
            assert linear.apply_flattened(project, arg).shape == (*shape[:-1], 7)
    assert calls == [(0, 5)] * 6
    linear.apply_flattened(project, torch.ones(2, 3, 5))
    assert calls[-1] == (6, 5)
    for x in (torch.empty(0, 5), torch.ones(3, 2, 5).transpose(0, 1)):
        assert linear.apply_flattened(lambda t: t, x) is x
    def failed(_):
        raise RuntimeError("kernel")

    with pytest.raises(RuntimeError, match="kernel"):
        linear.apply_flattened(failed, torch.empty(0, 3, 5))


def test_empty_linear_defers_to_fixed_core(startup, monkeypatch):
    from hcu_adapter.bridges import vllm_empty_linear as empty

    def upstream(fn, x):
        return fn(x)

    linear = SimpleNamespace(apply_flattened=upstream)
    monkeypatch.setattr(empty, "import_module", lambda _: linear)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert not empty.install()
    assert linear.apply_flattened is upstream


@pytest.mark.parametrize("choice,capturing,explicit_stream,dg_result,expected", [
    ("auto", True, False, "dg", "dg"),
    ("auto", False, True, "dg", "dg"),
    ("auto", True, False, None, "official"),
    ("lightop", True, False, "dg", "official"),
    ("lightop", False, True, "dg", "official"),
    ("auto", False, False, "dg", "native"),
])
def test_fp8_deepgemm_graph_and_non_default_stream_routing(
    startup, monkeypatch, choice, capturing, explicit_stream, dg_result, expected
):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from hcu_adapter.kernels import fp8_deepgemm_dtk as fp8_deepgemm, fp8_scaled_mm_cpp, scaled_mm_lightop

    module, _ = startup
    hcu_config._STATE["ops"]["vllm_scaled_mm"] = choice

    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch

        def register_fake(self, fake):
            pass

        def __call__(self, *args):
            return self.dispatch(*args)

    monkeypatch.setattr(torch.library, "custom_op", lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: int(explicit_stream))
    monkeypatch.setattr(scaled_mm_lightop, "supported", lambda *args: True)
    monkeypatch.setattr(scaled_mm_lightop, "scaled_mm", lambda *args, **kw: "native")
    monkeypatch.setattr(fp8_scaled_mm_cpp, "try_scaled_mm", lambda *args: None)
    dg_warmup = Mock(return_value=True)
    dg_try = Mock(return_value=dg_result)
    monkeypatch.setattr(fp8_deepgemm, "warmup", dg_warmup)
    monkeypatch.setattr(fp8_deepgemm, "is_device_warmed", lambda dev: True)
    monkeypatch.setattr(fp8_deepgemm, "try_scaled_mm", dg_try)

    assert bridge.install()
    assert dg_warmup.call_count == int(choice == "auto")

    a = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    b = torch.zeros((64, 64), dtype=torch.float8_e4m3fn).t()
    sa = torch.ones((4, 1), dtype=torch.float32)
    sb = torch.ones((64, 1), dtype=torch.float32)
    bias = torch.zeros((64,), dtype=torch.bfloat16)
    res = module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16, bias)
    assert res == expected
    if choice == "auto" and (capturing or explicit_stream):
        assert dg_try.call_count == 1
        assert dg_try.call_args.kwargs["bias"] is bias
    else:
        assert dg_try.call_count == 0


def test_fp8_deepgemm_kernel_guards_and_execution_contract(monkeypatch):
    from contextlib import nullcontext
    from hcu_adapter.kernels import fp8_deepgemm_dtk as mod

    calls = []

    def fake_fp8_gemm(a_pair, b_pair, d):
        aq, sa = a_pair
        bq, sb = b_pair
        calls.append((tuple(aq.shape), tuple(aq.stride()), tuple(sa.shape), tuple(sb.shape), d.dtype))
        d.fill_(2.0)

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def mk_cuda(t):
        return t.as_subclass(FakeCudaTensor)

    monkeypatch.setattr(mod, "_PROVIDER", fake_fp8_gemm)
    monkeypatch.setattr(mod, "_WARMED_DEVICES", {-1})
    monkeypatch.setattr(mod, "_device_supported", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)

    # Cold device inside stream capture must safely return None (never hipError 900).
    monkeypatch.setattr(mod, "_WARMED_DEVICES", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    a_cold = mk_cuda(torch.zeros((2, 64), dtype=torch.float8_e4m3fn))
    w_cold = mk_cuda(torch.zeros((32, 64), dtype=torch.float8_e4m3fn))
    assert mod.try_scaled_mm(
        a_cold, w_cold, mk_cuda(torch.ones((2, 1))), mk_cuda(torch.ones((32, 1))), torch.bfloat16
    ) is None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod, "_WARMED_DEVICES", {-1})

    # Singleton row with stride (0, 1) -> canonicalized to (K, 1), bias applied, FP16/BF16 supported.
    a1 = mk_cuda(torch.zeros((1, 64), dtype=torch.float8_e4m3fn).as_strided((1, 64), (0, 1)))
    w = mk_cuda(torch.zeros((32, 64), dtype=torch.float8_e4m3fn))
    sa = mk_cuda(torch.ones((1,), dtype=torch.float32))
    sb = mk_cuda(torch.ones((1,), dtype=torch.float32))
    bias = mk_cuda(torch.full((32,), 0.5, dtype=torch.float16))
    out = mod.try_scaled_mm(a1, w, sa, sb, torch.float16, bias=bias)
    assert out is not None and out.shape == (1, 32) and out.dtype == torch.float16
    assert torch.all(out == 2.5)
    assert calls[-1] == ((1, 64), (64, 1), (1, 1), (32, 1), torch.float16)

    # Kill switch & batch-invariance & alignment & cold capture guards.
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_fp8_deepgemm")
    assert mod.try_scaled_mm(a1, w, sa, sb, torch.bfloat16) is None
    monkeypatch.delenv("HCU_DISABLE_OPS")

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    assert mod.try_scaled_mm(a1, w, sa, sb, torch.bfloat16) is None
    monkeypatch.delenv("VLLM_BATCH_INVARIANT")

    # Unaligned K (not divisible by 16) rejected.
    a_bad = mk_cuda(torch.zeros((2, 24), dtype=torch.float8_e4m3fn))
    w_bad = mk_cuda(torch.zeros((32, 24), dtype=torch.float8_e4m3fn))
    assert mod.try_scaled_mm(a_bad, w_bad, mk_cuda(torch.ones((2, 1))), sb, torch.bfloat16) is None

    # Cold provider resolution must refuse while stream is capturing.
    monkeypatch.setattr(mod, "_PROVIDER", mod._UNSET)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert mod._resolve_provider() is None
    assert mod._PROVIDER is mod._UNSET


def test_fp8_deepgemm_warmup_switches_and_fault_isolation(startup, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from hcu_adapter.infra import kill_switch
    from hcu_adapter.kernels import fp8_deepgemm_dtk as mod, fp8_scaled_mm_cpp, scaled_mm_lightop

    assert "vllm_fp8_deepgemm" in kill_switch.SWITCHES

    monkeypatch.setattr(mod, "_PROVIDER", mod._UNSET)
    monkeypatch.setattr(mod, "_WARMED_DEVICES", set())
    monkeypatch.setattr(mod, "_WARMUP_FAILED_DEVICES", set())
    monkeypatch.setattr(mod, "_device_supported", lambda dev: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    resolve_spy = Mock(return_value=Mock())
    monkeypatch.setattr(mod, "_resolve_provider", resolve_spy)

    # 1. HCU_DISABLE_OPS, VLLM_BATCH_INVARIANT, and VLLM_HCU_USE_CUSTOM_OPS=0 all block warmup/warmup_device.
    for env_name, env_val in (
        ("HCU_DISABLE_OPS", "vllm_fp8_deepgemm"),
        ("VLLM_BATCH_INVARIANT", "1"),
        ("VLLM_HCU_USE_CUSTOM_OPS", "0"),
    ):
        monkeypatch.setenv(env_name, env_val)
        assert mod.warmup() is False
        assert mod.warmup_device(torch.device("cpu")) is False
        monkeypatch.delenv(env_name)
    resolve_spy.assert_not_called()

    # 2. Broken deepgemm provider during warmup_device is isolated, recorded as failed,
    #    and never interrupts eager FP8 GEMM dispatch (keeps native/Triton fallback).
    broken_calls = [0]

    def broken_provider(a_pair, b_pair, d):
        broken_calls[0] += 1
        raise RuntimeError("corrupt deepgemm wheel")

    monkeypatch.setattr(mod, "_resolve_provider", lambda: broken_provider)
    monkeypatch.setattr(mod, "_PROVIDER", broken_provider)
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")

    module, _ = startup
    hcu_config._STATE["ops"]["vllm_scaled_mm"] = "auto"

    class Op:
        def __init__(self, dispatch):
            self.dispatch = dispatch

        def register_fake(self, fake):
            pass

        def __call__(self, *args):
            return self.dispatch(*args)

    monkeypatch.setattr(torch.library, "custom_op", lambda name, fn, **kw: Op(fn))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 0)
    monkeypatch.setattr(scaled_mm_lightop, "supported", lambda *args: True)
    monkeypatch.setattr(scaled_mm_lightop, "scaled_mm", lambda *args, **kw: "native-ok")
    monkeypatch.setattr(fp8_scaled_mm_cpp, "try_scaled_mm", lambda *args: None)

    assert bridge.install()
    a = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
    b = torch.zeros((64, 64), dtype=torch.float8_e4m3fn).t()
    sa = torch.ones((4, 1), dtype=torch.float32)
    sb = torch.ones((64, 1), dtype=torch.float32)

    # First eager call triggers warmup_device -> catches error, records failure, still returns native-ok.
    assert module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16) == "native-ok"
    assert broken_calls[0] == 1
    assert mod.is_device_warmup_failed(a.device) is True
    assert mod.is_device_warmed(a.device) is False

    # Second eager call short-circuits failed device without retrying broken provider.
    assert module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16) == "native-ok"
    assert broken_calls[0] == 1

    # Subsequent captured call also falls back cleanly to official Triton without calling broken provider.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert module.triton_scaled_mm(a, b, sa, sb, torch.bfloat16) == "official"
    assert broken_calls[0] == 1

