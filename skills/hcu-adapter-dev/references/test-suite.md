# 自动化测试套件要求

共享机制的 framework-free 契约覆盖 import 和调用两个阶段。模型 lifecycle
测试须在新解释器阻断 vLLM、SGLang、Torch 导入后，执行真实注册、原子预检、
post-load/guard dispatch；另以真实 vLLM Worker/config 验证桥上的原覆盖查询、
空注册表短路和调用顺序。双宿主 bootstrap/import 回归不等于模型或 GPU 验收。
公开门面迁移须检查 source/wheel/install 来源及实际消费者的 callable ABI，
不能用安装成功代替宿主语义验证。

guard 的非 None 返回属于契约违规，不能被回调异常包装成主动 refused；分别断言
诊断分类、owner/operation/role、原异常 cause、后续 guard 不执行和 dispatch 状态
恢复。误返回的协程须关闭而不执行。修复共享 dispatch 时同步保留真实宿主入口回归。

共享 lifecycle 的 CPU 门禁包含 `test_runtime_lifecycle.py`、实际双宿主
`test_bootstrap.py`、portable sequence/isolation 子集，以及原 vLLM 健康、
selector 和真实 metadata/spawn 门禁。双宿主 import 探针拒绝框架/Torch/
kernel/provider import；named consumer 回归不得冒称 SGLang engine 试验。

vLLM 扩展生命周期：source 与独立 wheel installed 分开跑。check_health 的
必需参数须在激活前拒绝；报告替换/重复、sink 失败、caught error 后其他
selector、实际 fork 格式化窗口均需断言。public registry clear/foreign 必须
经真实官方 selector 验证，不以直接 checker 测试替代。见
`docs/vllm-flash-registry.md`；不把 CPU 协议验证当作数值验收。

目标：**adapter API 全绿 ⇒ 官方 sglang 在 HCU 上无大问题**。为此每个出口
API 必须覆盖四个质量维度，缺一不可（每个维度都有历史 bug 背书）：

CT-FP8 CPU 参考回归见 `test_checkpoint_quantization_reference.py`：
真实小型 Qwen3 safetensors、官方加载器、独立 Linear QDQ 数学对拍、
逐个 tensor 核对及实际逐层 QDQ 观察；缺层 QDQ、错误反量化、
加载缺失、未绑定权重和格式不符必须拒绝。与
`test_l15_checkpoint_reference.py` 一起在 HOSTnone/隐藏 GPU 的干净进程运行，
不得用取消量化或放宽原模型精度阈值来使参考通过。

## 四质量维度

vLLM mHC 安装态生命周期探针为 `tests/tools/_probe_vllm_mhc_lifecycle.py`，
其 CPU 身份 double 与真实 native/GPU 门禁分开。官方 Torch 复用仍须数值、
同地址变输入 Graph、长/短/空批次和 layer/e2e golden。capture 不执行 Graph；
先 replay 核对原输入基线，空 Graph 单列。原门槛下 vendor 大 batch 舍入
失败保留，不得用另一参考或另一实现追认原 fused 通过。

vLLM 0.33 的 draft-weight-update 真实路径会遍历 draft model 来恢复 source
LM heads。CPU runner 夹具须返回空 `torch.nn.Module`，namespace 不满足
官方契约；保留真实遍历，不把它 mock 掉。多次 spawn 的整文件预算与
每个子进程 timeout 分开计算，截断后须保留原日志，以独立完整运行补证。

vLLM dense FP8官方fallback接线探针：`tests/tools/_probe_vllm_fp8_linear.py`
直接验证既有官方provider；`_probe_vllm_fp8_family.py` 验证runtime正式注册、
官方选型、QuantFP8及apply_weights完整链路。非单位tensor/token/channel尺度、
bias和三波变输入Graph必须对拍FP32；只验证的gfx936不为gfx938背书。
桥接契约由 `tests/adapter/test_vllm_fp8_bridge.py` 离线覆盖。命令与退出条件
见 `docs/frameworks/vllm032.md`，禁止通过伪CDNA或放宽native Torch支持谓词接线。

vLLM 启动故障回归须覆盖异常 `__str__` 自身失败（普通 Exception 与
BaseException）、格式化期间实际 fork、父子 health/同进程 retry 持续拒绝。
公开 ExtensionCommitError 经坏字符串 wrapper 包装也须保留真实 FAILED
报告并停止后续 owner；干净 optional 的诊断失败仍保持原有降级语义。
使用实际 metadata/官方 general-plugin loader 与 spawn/unpickle 验证新安装
产物；源码计数和旧 wheel 证据不可转授。该 seam 不引入算子质量晋级。

CPU required-policy 用例须显式隔离 native ABI 与 FP8 注册前置条件，避免
在被测 required 检查前退出。runtime ABI 用例保留真实官方 loader 和无效库
负控，只隔离后续 FP8 provider；扩展替身须接收并检查公开
`health_check_sink` 参数。前置隔离不能用于设备或 native ABI 验收。

| 维度 | 断言 | 不测会漏掉的 bug（真实案例） |
|---|---|---|
| 1 数值契约 | vs torch fp32 参考：cos ≥ 0.9999 且 maxrel ≤ tol | rope cache 半分布局（fbc540c）："能跑"但语义错 |
| 2 graph-safety | capture→replay 换新输入，输出必须跟随 | AiterCustomAllreduce 图内重放损坏（1eb038d）：eager 全对 |
| 3 场景变体 | 短/长 prompt、奇数长度、变长打包、因果/非因果 | FA/AR 类 bug 只在特定 size 出现 |
| 4 集成金标 | 层级隐藏态对齐 + e2e golden | 单算子都对、组装点错（路由/量化衔接） |

**断言规范**：bf16 链路 top-k 平局重排是常态 → e2e 用分布级断言
（top-k 集合带内 / 文本金标 / 语义锚点），不逐 token 比相等。
算子级用 `cos + maxrel` 双指标：布局类 bug 会毁 cos，噪声不会。

tol 参考：bf16 maxrel ≤ 5e-2（GEMM 类，excess ≤ 1.05× 输入舍入下限）、
fp16 ≤ 1e-2、fp32 ≤ 1e-4；AR 类用 `tol × max|x|` 的自适应 atol。

## 文件清单与分类规划（73-296：单测越多越要先分好类）

**分类原则**：一级按运行环境/对象（cpu / gpu 自有 kernel / vendor 高危 /
bench / tools），二级按算子域。命名即分类：`test_<域>_<维度>.py`。

```
tests/
  test_ops_cpu.py            # CPU 契约面（torch 参考档+包装面），任何机器跑
  kernels/                   # sgl_kernel 自有算子（GPU）
    test_elementwise.py      #   silu/gelu 系列：契约+graph-safety
    test_layernorm.py        #   rmsnorm/fused-add/gemma：契约+graph-safety
    test_rope.py             #   neox/interleave：契约+cache 布局回归(fbc540c)
    test_moe_gate.py         #   topk 系列：排序/tie-break/共享专家契约
    test_moe_align.py        #   align/sum：capture 回归（527ad97）
    test_kvtransfer.py       #   transfer_kv_*：索引契约
  vendor/                    # 高危 vendor 压测（一份矩阵多后端）
    test_allreduce.py        #   aiter AR：eager+graph-replay+gate 三态
    test_flash_attn.py       #   FA 场景矩阵+graph-replay（探针式后端）
  bench/                     # 性能/并发基准（非门禁，长跑）
    gsm8k_eval.py            #   GSM8K-N 并发精度快评
  tools/                     # 排查工具（手动，_ 前缀约束同旧）
    probes（rope/rms/gemm/graph-safety 探针，HCU_ADAPTER_ROOT 可覆路径）
    run_triage.py            #   四级定位入口
    _ref_forward_h/_bisect_cmp   # 层对齐参考与二分
```

**门槛连接**：门禁 = `test_ops_cpu.py` + `kernels/` + `vendor/` 里的 gate 测试
（fast 集合）；`vendor/` 的 stress 与 `bench/` 为 nightly/按需。
单测新增一律先进对应二级域文件，不为每个 bug 新开文件（回归用例打注释标
bug 号，如 fbc540c/1eb038d）。

## 高危 vendor 压测矩阵

vendor 同事自测通过的 ≠ 我们场景能过。接入 vendor 档（或怀疑 vendor
kernel）时，以下矩阵是最低要求：

**custom all-reduce**（`_ar_worker.py`）：
- 尺寸 8K/64K/256K/1M/8M 元素 × dtype bf16/fp16/fp32；
- eager vs **fp32 精确和**（all_gather 后 fp32 累加，不用 NCCL 当参考——
  它也在被测链路里，只做 harness sanity）；
- graph capture 后 replay 4 次、每次换新输入——检测"烘焙/损坏"两类。

**flash attention**（`vendor/test_flash_attn.py`）：
- (qo,kv) ∈ {(1,1),(1,7),(1,127),(1,1024),(3,129),(17,1023),(127,127),
  (128,128),(129,257),(1023,1023),(1024,1),(2051,2051)}，
  causal 双向 × head_dim {64,128} × dtype {bf16,fp16}——重点奇数长度、
  qo≠kv、2 的幂边界 ±1；
- graph-replay 变输入（decode 形状）。

新后端接入：在 `vendor/test_flash_attn.py` 的 `load_backends()` 注册一个
探针类（包一层把统一入参翻译成该后端 ABI），矩阵自动全量跑一遍。

## 新增算子的最低测试配置

既有开关也须验证 `hcu_env.resolve` 的值和来源，再经真实 installer
验证路由。DeepGEMM 的 masked BF16/FP8 曾漏登 REGISTRY，
`enabled` 将未知键的 `None` 当作开启，导致显式 0 被忽略；
回归见 `tests/adapter/test_deepgemm_env.py`，默认、配置、显式覆盖分开验证。
该 CPU provider 替身测试只证明接线，不为 vendor 数值背书。

FP8 grouped GEMM 小形状门见 `test_gemm_fp8.py` 的
`test_fp8_grouped_expert_contract`：反量化参考分别展开 per-token-group
与 128×128 block scale；覆盖有符号输入、非单位尺度、strided scale、
空专家/padding 禁写及 64-row aligned contiguous 尾 tile。graph 必须
同时更新输入/权重/尺度与 counts/expert IDs。该直接内核合同不能
代替真实 DeepEP 分布式 dispatch/combine 或模型精度证据。

GDN target-verify vendor 路由的回归在
tests/kernels/test_gdn_verify_aiter.py，接线在 gdn_aiter.py；保持原函数对象和
缓存别名，不能只换一个 module 属性。真实 SGLang gate 是二维 [tokens, heads]，
dt_bias 可为 BF16，线性 MTP 的 parent map 可为 None；这些变体不能用只有
三维 gate / FP32 bias / tree 的夹具代替。对拍独立 FP32 递推、全部快照槽位及
初始状态不被写回；Graph 同时覆盖首次 auto 调用就在 capture 内与多轮变输入。
auto 的架构探测须使用已分配输入 tensor 的设备，不在安装时初始化默认 GPU。
vendor 数值夹具须在隔离的函数命名空间显式绑定 AITER，避免进程默认 auto
把范围外的 ragged/fixed 变体回退成上游、造成误测；不能重绑全局入口影响同车测试。
auto 正面设备测试仅在已验证构建/架构运行，其他环境明确 platform skip；
CPU 接线仍覆盖未验证版本/架构/合同回上游和显式 triton/总闸优先级。
vendor 已执行后的异常不能重试上游，因为快照可能已经写入。

`aiter_hip` 的回归使用 gfx936/gfx938、H8/HV24、H16/HV32 或 H16/HV48、BF16 QKV、K=V=128 和
draft4 VERIFY。设备用例直接对拍 AITER HIP 与上游 Triton 的输出和 FP32
快照，核验初始状态与未写槽位，并在 Graph 重放时更换输入及索引。接线用例
检查显式选择、架构与形状回退、快关优先级及原别名接管。


BoltOps HIPC 编译子进程也须隔离宿主启动环境：其缓存标识包含
aicc --version 的完整输出；继承 SGLang PYTHONPATH 时，Python helper 会把
带时间戳的 adapter 日志混入版本输出，导致标识不稳定并反复冷编译。
可在测试 runner 通过 vendor 公开 BOLT_OPS_AICC 指定包装器，仅在 exec
同一 aicc 时设置 HCU_ADAPTER_HOST=none、_HCU_ADAPTER_ACTIVE_HOST=none
并清空 PYTHONPATH；主测试进程继续使用真实 SGLang 环境。保留编译参数、
数值断言和原始 FAIL，此隔离不能作为放宽门禁的理由。

channel-FP8 MoE 的三组 swiglu-clamp 用例位于 tests/kernels/test_aiter_moe.py。
gfx936 当前没有可执行的 AITER channel-FP8 MoE provider，测试在执行时读取
当前分配设备的真实 gcnArchName（去掉冒号后的 feature suffix），于分配 tensor
前明确 skip；不在模块收集阶段初始化设备。其他架构继续要求 AITER 实际执行，
并保留原数值阈值与变输入 Graph 检查，不能因 provider 返回 None 而通用跳过。

Mamba2 graph 数值门见 `test_l15_execution_chains.py` 的
`test_mamba2_decode_fresh_input_graph`：独立 CPU FP32 计算投影、卷积、
SSM 与门控归一化，保留激活存储 dtype。捕获后连续三轮改变输入与
映射槽位，参考状态独立递推；同时检查输出、卷积/SSM 状态和其他槽位
不被改写。仅 replay metadata、同输入 replay 或仅检查输出不足以覆盖
状态链路；组件通过也不能外推为 scheduler/speculative/真实权重模型通过。

契约测试（维度 1）必带；进 decode 链路的加维度 2（参照
`_graph_safety_probe.py` 模式）；vendor 档再加维度 3 压测 + 快关。
跑法写在文件 docstring，容器外开发时用 `HCU_ADAPTER_ROOT`/`HCU_CKPT`
覆盖探针路径。

## 单测脚手架三段式（新算子测试的起步模板）

照 `tests/kernels/test_gemm_int8.py` 的骨架抄，三段缺一不可：

```python
"""<算子名>（<语义一句话>），GPU contracts.          ← 段0: docstring 带跑法
Reference math: <参照口径，如 fp32 dequant 对照>
Run: pytest tests/kernels/<file>.py -v (HCU node)
"""
import pytest, torch
import sgl_kernel

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires HCU/CUDA device")

# 段1: 形状矩阵 —— 覆盖 decode 最小 M / graph-pad M / 奇数维 / TP 切片
SHAPES = [(1, 512, 512), (17, 1024, 512), (64, 2048, 1024), (1, 128, 128)]
DTYPES = [torch.bfloat16, torch.float16]

# 段2: torch/fp32 参照 —— 数学只写一遍，kernel 调用一次
def _ref(x, w, ...):
    return <torch 或 fp32 解晰实现>

# 段3: 断言 —— 容差按精度类型选型（速查见下方容差选型行）
@pytest.mark.parametrize(... )
def test_xxx(...):
    out = sgl_kernel.<op>(...)
    ref = _ref(...)
    torch.testing.assert_close(out, ref, rtol=..., atol=...)
```

- **顺序纪律**（governance §7.3 维护闭环 / SKILL 法则 9）：算子类单测先于 e2e；seam 类 "one
  pit, one test"（e2e 探明的坑修复时必带离线复现）；
- 容差选型速查：fp32 数学 rel≤1e-3~5e-3；bf16 kernel cos≥0.999 或
  1-ULP 单舍入差；量化路径按既有同类（int8 rel~0.02 / fp8 逐位或 8e-3）；
- 形状矩阵必含：最小 M(=1)、graph pad 桶、奇数(2 的幂 ±1)、TP 切片维。
## 宿主与源码来源

混合门禁的 SGLang 桥探针使用完整 SGLang 依赖及显式
`HCU_ADAPTER_HOST=sglang`；vLLM 的真实 general-plugin 回归在独立进程
选择对应宿主。不得把 SGLang 六参数 RMS 桥装到 vLLM 进程。
从 `ci/`、`tools/` 或 `tests/tools/` 启动源码检查时，启动前把目标 checkout
放入 `PYTHONPATH`，并核对 `hcu_adapter.__file__` 与 catalog 来源。
`HOST=none` 只关闭桥安装，不阻止 sitecustomize 提前导入已安装的 Adapter；
脚本运行后再改 sys.path 可能混用已缓存包。缺桥的 skip 单列，不能算设备通过。

Mamba verify-state scatter 的回归位于 `tests/kernels/test_mamba_state_scatter.py`
和 `tests/adapter/test_mamba_state_scatter_bridge.py`：复制路径要求完整目标状态按位
相等，覆盖非 identity source-row、无效 source/destination/step、entry 尾块和外层
stride；Graph 同时改变输入值与映射元数据。桥接测试保留已缓存 wrapper 别名，
并验证 fresh-process 显式快关与 spawn 子进程。真实桥接夹具必须兼容自动 bootstrap
已经安装路由的进程：隔离原始 JIT 后测试，再恢复进入测试前的绑定，不能把
HOSTnone 单独通过误作完整 suite 兼容证据。

Mamba scatter routing CPU regressions exercise exact gfx936/gfx938 architecture names
and feature suffixes, per-input-device probe caching, retained aliases and source-row
arguments, plus rejection of other architectures and dtype/device/size contracts.
The real wrapper/Graph and spawn probes accept either supported HCU architecture;
a CPU skip does not validate gfx938 device execution or serving.

GDN verify auto qualification admits gfx936/gfx938 on the matched DTK stack,
without a fixed batch ceiling. Positive batch size, packed TP2/draft4 shapes,
dtype/layout/index and state/snapshot contracts remain mandatory. CPU routing
covers both exact architecture names and feature suffixes beyond the former
18/64 limits, including empty-batch rejection.

Device regressions compare AITER and upstream Triton at N=65/128/256/512 with
BF16/FP32 bias and linear/tree parents. The entire written snapshot pool is
checked in bounded blocks against a CPU copy of the Triton result; untouched
slots and source state must remain exact. Independent FP32 recurrence additionally
checks first/middle/last active sequences. N=128/512 Graph tests replay the
original data and three changed-input/source-index/destination-index/parent maps,
including a zero-length padded row. N=128 also covers first-call auto capture.
An explicit low-free-memory skip is a resource condition, not device qualification;
only executed cases count as numerical evidence.

### SGLang Hook 别名 CPU 扫描

`tests/adapter/test_hook_aliases.py` 覆盖真实 HookRegistry、已缓存的
`_apply_target`、类替换顺序、classmethod/staticmethod、改名别名、
新模块/新别名、自定义 getter/setter 和命名空间、异常传播、源码漂移、
关闭回退、缺少原生构建条件及缓存哈希校验。原生用例必须确认辅助扩展已加载；
不支持平台或缺少编译条件应显式 skip，不能以官方回退通过冒称原生路径通过。
性能比较还须核对完整 Hook 应用集合，并记录无采样服务就绪总耗时及输出检查。
组合优化证据与最新基点迁移后的验收分别记录，见
`docs/sglang-startup-hook-aliases.md`。


## 2026-12-07 MiniMax-M3 01-jit-hip

仅迁入 fused Gemma QK-norm/RoPE 的 HIP float2 成员访问与 decode TopK launch bounds；hash TopK 的设备检查使用上游已有 kDLGPU，不叠加第二套宏。编译输入生成到内容寻址缓存，保持社区源码只读。

CPU 验证：`tests/test_ops_cpu.py tests/adapter/test_jit_sources.py`。测试覆盖 immutable compiler bundle 或窄 launcher 接线；GPU 数值、变输入 Graph 与完整模型性能分别验收，不以 CPU 通过晋级。

本批 nmz26 / Python 3.12 实际检查：L0 通过；58 passed, 16 skipped in 8.15s。完整 GPU 门禁另存独立报告，未将该批标记为全设备或整模验收。


### 2026-12-08 首批 fork 分支复验

本次首批基点为 adapter `68487b34dc8d3a84a3a3882206793b6ab88b6bd0`，
组合使用 plugin `release/sglang_v0.5.22` 的 `60a48eaa07ad2221935c2444a63c7659bc8873bf`
加 MiniMax-M3 `01-compat`，official 为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。
nmz26 的既有 Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 环境中，显式从
本分支导入源码并令 `HCU_ADAPTER_HOST=none`：L0 GREEN，31 warnings；
`tests/test_ops_cpu.py tests/adapter/test_jit_sources.py` 为 58 passed、16 skipped。

本次仅复验首批 JIT 兼容增量；没有重跑完整 adapter GPU/bridge/vendor/ops 门禁。
2026-12-07 组合验证中已有的全量门禁失败仍未解除，不能将本次定向通过
写成完整门禁通过。此首批分支没有独立模型性能或精度结论。

### 2026-12-09 最新 release 基点的首批验证

本轮 release 基点为 `060260abc6b0cdc94615f394207050a753ec70dc`，测试源码提交为
`9b6d1a72a706d03c07be58709c9cf644aca593d8`。本批运行时代码及 JIT 定向测试与
12 月 8 日分支逐字节一致；组合 plugin 测试源码为
`5770e54f117cb2e0aac8d6f9621577b477f6a16d`，其基点为
`e0847c1f15b09ddfd68981bb21044ee4a7657c7c`。official 仍固定为
`baa9befa381511cd4d56f83980951e5a45fffc6d`，这些个人分支尚未合入上游。

nmz26 既有 Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 环境下，显式绑定
本轮源码和配置已核对的任务目录 dist-info。L0 GREEN（31 warnings）；
`tests/test_ops_cpu.py tests/adapter/test_jit_sources.py` 为 58 passed、16 skipped。
本轮另实际执行 kernel/adapter/vendor 全量命令和 ops triage，结果仍未通过：

- 首次全量尝试等待容器全局 Torch extension 缓存中 12 月 7 日遗留的锁，
  无编译子进程。保留中断记录，改用任务目录 `TORCH_EXTENSIONS_DIR` 重试，
  未清理全局缓存或修改全局安装。
- 独立缓存重试收集 2394 项，选择 2393 项；在中断前已出现三个失败：
  `test_dsv41_int8_native.py::NativeABI::test_quant_gemm_packed_and_changed_input_graph`、
  `test_flashinfer_rope.py::test_real_diffusion_rope_helper` 和
  `test_l15_execution_chains.py::test_w8a8_int8_moe_chain[33-2]`。
- 随后 `test_quantized_linear_chain[1-fp8]` 超过 196 秒没有进展；py-spy 显示
  在 Graph capture 中调用 official `_apply_fallback_scaled_mm` 的 `torch._scaled_mm` 时等待，
  与此前记录栈一致。仅中断本任务进程，退出码 143；完整套件未执行完，
  未执行项不能算通过。本轮没有逐项重跑这三项在最新 adapter 基点的对照，
  不将现象一致直接写成已完成归因。
- ops 的默认 GLM checkpoint 路径不存在，RoPE 探针报环境输入缺失。
  RMSNorm、BF16 GEMM 和 bridge Graph safety 探针通过。内核子套件重复出现
  上述 FP8 Graph 栈，两次采样间隔约 52 秒未变；保留栈后中断该子进程，
  由 triage 继续其余探针。ops 仍按失败记录，不声明完整内核或 vendor 门禁通过。

本轮命令与原始日志为任务证据中的 `checks.json`、`full-checks.json`、
`adapter-full.log`、`adapter-ops.log` 及对应中断、栈记录。生成的 HIP 构建输入
单独归档，不纳入本批源码提交。个人 fork 保存范围仍为首批 HIP JIT 兼容修复；
未创建上游 PR，未运行本首批整模生成、性能或精度验收。

## MiniMax-M3 native extend 候选回归

`tests/adapter/test_native_extend_launch.py` 验证私有 launcher/helper globals、
合同外委托、结构漂移拒绝，以及默认关闭、config 选择、显式 env 覆盖与
真实 HookRegistry 幂等注册。`HCU_NATIVE_EXTEND_LAUNCH=1` 仅在新进程接入；
catalog 的 `native_extend_launch: native` 仍为 candidate。

`tests/kernels/test_native_extend_attention.py` 在 gfx938 上执行真实官方
Triton kernel，覆盖 BF16 64/4 heads、D128、FP8 KV、page64，extend 长度
1/17/65/127、空/非空前缀与混合请求；非单位 K/V scale 和非连续 KV slot
索引分别进入独立 Torch FP32 reductions 参考。参考必须包含官方 FP8-prefix
路径对 Q、未归一化 P 的 QDQ，不能把遗漏量化边界的纯 FP32 attention
当作相同数学。预热后 capture，三轮修改 Q/K/V、cache 与 indices 再 replay；
同时确认官方平台 globals 未被改写。

2026-12-10 在最新 release 基点
`8c161ec046c886d4a977d62e874a71141a7ea0a4` 上复验，official 固定
`baa9befa381511cd4d56f83980951e5a45fffc6d`：nmz26 / gfx938 /
Python 3.12 / Torch 2.13.0 / HIP 7.2.26365。L0 GREEN（31 个既有 warning），
CPU 定向 67 passed，新增 GPU 数值与变输入 Graph 4 passed。首次 GPU 参考
遗漏 Q/P QDQ 的失败日志保留；修正参考后通过，未改运行时代码或放宽断言阈值。
全量命令以 `-x` 在 INT8 native 量化用例停止：149 passed、1 failed、
10 skipped、1 deselected、1 xfailed；同一最新干净上游基点定向复跑也在
相同两个整数值上差 1。本批不改该 INT8 测试；未执行部分不算通过。
ops triage 中 RMSNorm、BF16 GEMM 和 bridge Graph safety 通过；RoPE 探针因
默认输入 `/public/share/GLM-5-W4A8_V2_6/config.json` 不存在而失败。后续
kernel 子套件未完成，保留已有输出后终止本任务，因此 ops 不记为通过。
组件通过不代表完整模型、实际 Plugin 消费链或性能验收。

## 2026-12-10 MiniMax-M3 非 PD 组合提交复验

组合分支从 release `8c161ec046c886d4a977d62e874a71141a7ea0a4`
为基点，将 native extend 与 INT8 quantizer oracle、公开 RMSNorm Graph 探针
放入同一上游候选；official 固定
`baa9befa381511cd4d56f83980951e5a45fffc6d`。INT8 oracle 使用 FP64 判断
半整数不确定区间，区间外仍要求精确整数，并增加错误整数负控；最终 GEMM
浮点阈值不变。

nmz26 / gfx938 / Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 实际结果：
L0 GREEN（31 个既有 warning）；CPU 定向 68 passed、3 subtests passed；
native extend 与 INT8 packed/unpacked/变输入 Graph 合并定向为 10 passed、
3 subtests passed；RoPE、RMSNorm output/residual 与 TopK 公开 Graph 探针三项通过。

完整 kernel/adapter/vendor 命令以 `-x` 执行到 diffusion 平台导入错误停止：
266 passed、1 failed、12 skipped、1 deselected、1 xfailed、3 subtests passed。
同一最新干净 adapter 基点定向复现
`test_real_diffusion_rope_helper` 的 `current_platform` ImportError。本组合不修改
diffusion 平台模块；未执行部分不算通过。完整模型准确率与性能未在该组合
分支重跑，plugin 的组件与历史服务结果单独记录。

验证完成后同步最新 release
`8ee781160ec2036aab3be2bb0d16442fb01a0b58`；新增 GLM-5.3 配方与本组合无
文本冲突。同步后 L0 与 CPU 定向重新通过；设备专项涉及的 native extend、
INT8 和 Graph 文件未被上游 merge 改动，完整门禁的基线失败边界保持上述记录。
