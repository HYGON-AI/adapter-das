# HCU Adapter 环境变量手册（调试覆盖层）

> **2026-10-12 起定位调整**：后端选择的正式机制是**配置文件** `hcu_adapter.yaml`
>（手册见 [config.md](config.md)，交互生成 `tools/hcu_config_wizard.py`）。环境
> 变量降级为**调试覆盖**：显式设置仍最高优先（一键临时回退不用改文件），但正式
> 部署零环境变量。新功能只加配置项，不加环境变量。

**三原则**（客户交付口径）：

1. **一个手册**：所有变量都在本文件，没有口口相传的隐藏开关。
2. **自动适应**：变量由平台探测（arch/wheel/参数）自动裁决，**正确部署零环境变量**。
3. **显式兼顾调试**：显式设置永远优先于自动规则；启动日志打印每个生效值及来源
   （`explicit` / `config` / `auto` / `default`），一行看清当前激活状态：
   ```
   HCU adapter env: HCU_AITER_AR=refused(old-aiter graph bug)(auto) HCU_MQA_EMU=1(explicit)
   ```

裁决顺序：**显式 env > 配置文件（hcu_adapter.yaml）> 自动规则 > 默认值**
（hcu_env.resolve 实现；配置文件机制见 [config.md](config.md)）。注册表在
`hcu_adapter/hcu_env.py`（新增变量必须同时登记本手册）。算子后端的
正式选择走配置文件；运行时每算子实际谁在跑，看启动日志 `HCU adapter runtime:`
行或 `HCU_ADAPTER_DUMP`（规约见 [governance.md](governance.md) §4）。

## GLM-5.3 的镜像启动配置

发布脚本通过 `HCU_CONFIG` 指定配方，使用官方入口 `python3 -m sglang.launch_server`。
wheel 内置的 GLM-5.3 配方见下表。已有的 `HCU_CONFIG` 优先。以普通 FP8 IFB DP8/EP8 为例：

```bash
export HCU_CONFIG="${HCU_CONFIG:-builtin:glm53-fp8-ifb-dp.yaml}"
```

该脚本使用 full Decode Graph，每个 attention DP rank 最大 Graph BS 为 4，
全局 `--max-running-requests 32`。未设置 `HCU_CONFIG` 时沿用 adapter 原有的
配置文件查找顺序；没有部署配置时使用各组件的默认值。GLM 配方由脚本显式选择。
每份配方在 `hosts.sglang.env` 下列出该场景的设置。

| 文件 | 适用的启动脚本 |
|---|---|
| `glm53-w4a8-ifb.yaml` | W4A8 IFB TP8/EP1 |
| `glm53-w4a8-prefill.yaml` | W4A8 Prefill PP2/CP8/EP8 |
| `glm53-w4a8-decode.yaml` | W4A8 Decode DP16/EP16 |
| `glm53-w4a8-supernode-prefill.yaml` | 超节点（Supernode BW1300 4×144G）W4A8 Prefill 1P8（PP1/TP8/CP8/EP8 MegaMoE fabric） |
| `glm53-w4a8-supernode-decode.yaml` | 超节点（Supernode BW1300 4×144G）W4A8 Decode 1D16（TP16/DP16/EP16 MNVL DeepEP low_latency） |
| `glm53-w4a8-8gpu-prefill.yaml` | 标准 8 卡机（`gfx938`）W4A8 Prefill 1P8（PP1/TP8/CP8/EP8 MegaMoE ipc） |
| `glm53-w4a8-8gpu-decode.yaml` | 标准 8 卡 RDMA 机（`gfx938`）W4A8 Decode 1D8/1D16（GDA，`ROCSHMEM_IPC_MNVL=0`） |
| `glm53-fp8-ifb-cp.yaml` | FP8 IFB CP8/EP8 |
| `glm53-fp8-prefill.yaml` | FP8 Prefill CP8/EP8，含 PP1 和 PP2 |
| `glm53-fp8-ifb-dp.yaml` | FP8 IFB DP8/EP8（普通或 HiSparse），或 DCP4/attention DP2/EP8 |
| `glm53-fp8-decode.yaml` | FP8 Decode DP8/EP8、DP16/EP16、DP32/EP32（含 HiSparse） |
| `glm53-flash-fp8-prefill.yaml` | GLM-5.3-Flash Channel-FP8 Prefill（`glm5_next_text` / `glm5_next` / `glm5v_next`，hidden=4096, experts=288） |
| `glm53-flash-fp8-decode.yaml` | GLM-5.3-Flash Channel-FP8 Decode（含 TileLang KDA Verify / Defer Commit 与 LightOp Decode Gather） |
| `glm53-flash-fp8-ifb-dp.yaml` | GLM-5.3-Flash Channel-FP8 IFB DP（支持 `--dcp-size` 自动切换 `SGLANG_DSA_FUSE_TOPK`） |

选用内置配方时，`--model-path` 必须指向本地权重目录。Adapter 读取目录下的
`config.json` 核对量化类型，并检查 HCU plugin 是否启用。Flash-FP8（`glm53-flash-fp8-*.yaml`）识别 `model_type` 为 `glm5_next_text`、`glm5_next` 或 `glm5v_next`（嵌套 `text_config` 同等支持），且 `hidden_size=4096`、`n_routed_experts=288` 的 compressed-tensors Channel-FP8 权重。Prefill 和 Decode 分别要求
`--disaggregation-mode prefill` 和 `--disaggregation-mode decode`。IFB 使用默认模式，
也可显式传 `--disaggregation-mode null`。FP8 `ifb-cp` 要求 `--enable-prefill-cp` 和
大于 1 的 CP 宽度，省略 `--attn-cp-size` 时使用 TP 宽度。该配方不支持 attention DP 或 DCP，
包括 CP 下由 `--dp-size N` 隐式开启的 attention DP。FP8 与 Flash-FP8 `ifb-dp` 要求大于 1 的
`--attn-dp-size`，也支持旧写法 `--dp-size N --enable-dp-attention`（`N > 1`）。

查看[镜像内置 YAML](../hcu_adapter/launch_configs)。显式 env 优先于 YAML。
FP8 与 Flash-FP8 `ifb-dp` 在 `--dcp-size > 1` 时自动设置 `SGLANG_DSA_FUSE_TOPK=0`，其余情况
沿用原 DP 配方的值 `1`。长期定制可复制所选 YAML，
编辑后通过 `HCU_CONFIG=/path/to/your.yaml` 指定。Adapter 按实际启动参数继续派生
FP8 与 Flash-FP8 的角色设置，自定义 YAML 可覆盖派生值。SGLang 的 `--config` 提供启动参数底稿，命令行参数优先。
启动日志将镜像内置值和自定义文件值标为 `config`，环境覆盖标为 `explicit`。

发布版的旧 `builtin:` 文件名仍可加载，启动时会提示替换名称。

| 旧文件名 | 新文件名 |
|---|---|
| `glm53-fp8-prefill-cp8.yaml` | `glm53-fp8-prefill.yaml` |
| `glm53-fp8-ifb-cp8.yaml` | `glm53-fp8-ifb-cp.yaml` |
| `glm53-fp8-ifb-dp8.yaml` | `glm53-fp8-ifb-dp.yaml` |
| `glm53-fp8-ifb-dcp4.yaml` | `glm53-fp8-ifb-dp.yaml`（旧名默认保留 `SGLANG_DSA_FUSE_TOPK=0`） |
| `glm53-w4a8-ifb-tp8.yaml` | `glm53-w4a8-ifb.yaml` |

FP8 Prefill 共用同一份 YAML。PP1 保留 K1 自动构建和 fused top-k，PP2 保留
BF16 router 和 Mooncake 目标设备亲和性。K1 自动构建的适用拓扑由 plugin 检查，
当前为 TP8/CP8/EP8/PP1。

FP8 IFB CP8、DP8（含 HiSparse）和 DCP4 的 YAML 设置 `SGLANG_HCU_LIGHTOP_PAGED_MQA_NATIVE_SCHEDULE=1`，由 LightOp 自行调度 paged MQA。显式设置为 `0` 可恢复传入调度表。其他配置未指定此项时沿用 `SGLANG_HCU_GLM53_FP8_DECODE_NATIVE_OPS` 的原有行为。

GLM-5.3 W4A8 Decode、FP8 Decode 和 FP8 IFB DP8 配方设置 `SGLANG_HCU_DRAFT_VP_AITER_GATHER=1`。使用配套 plugin 和官方入口时，EAGLE top-1、TP 等于 attention DP、开启 DP LM-head 且 PP/CP/DCP 均为 1 的拓扑会按每节点 TP rank 数自动选 VP8 或 VP4。AITER 收集隐藏状态，RCCL 汇总候选 token。显式的 `--speculative-draft-lm-head-vp-size` 优先，设为 1 可关闭 VP。要在相同 VP 组大小下对照 RCCL，请固定该参数并设置 `SGLANG_HCU_DRAFT_VP_AITER_GATHER=0`。

GLM-5.3 超节点（Supernode，BW1300 `gfx938` 4×144G）专属 W4A8 配方拆分在 `glm53-w4a8-supernode-prefill.yaml` 与 `glm53-w4a8-supernode-decode.yaml`：Prefill 侧开启 MegaMoE `fabric` 直通与 PD 尾块/CP 优化，Decode 侧开启 `ROCSHMEM_IPC_MNVL=1`（`NPES=32`）、`DEEPEP_ENABLE_LL_LAYERED_OPT=0`、`LIGHTOP_GFX938_DECODE_OPT=1`（opt-in `gfx938` Decode 快路径）与纯 LightOp 融合（禁用 `hcu_ops`），且 P/D 两侧均使用 FP8 Index-K（不设 `SGLANG_DSA_HCU_INT8_INDEX_K_CACHE=1`）。面向标准 8 卡 `gfx938` 服务器的纯 LightOp 配方拆分在 `glm53-w4a8-8gpu-prefill.yaml` 与 `glm53-w4a8-8gpu-decode.yaml`：Prefill 侧改用单机 MegaMoE `MEGAMOE_DCU_PEER_MEMORY=ipc`（不走 `fabric`），Decode 侧固定 `ROCSHMEM_IPC_MNVL=0`、`ROCSHMEM_BACKEND=gda`、`DEEPEP_ENABLE_LL_LAYERED_OPT=1` 与 `LIGHTOP_GFX938_DECODE_OPT=1`（不锁死 `ROCSHMEM_GDA_PROVIDER`，`shca` 网卡机器可由部署方显式设置，Mellanox `mlx5` 机器直接沿用默认）。原有 `glm53-w4a8-{prefill,decode,ifb}.yaml` 继续保留为非超节点 8 卡机（BW1000 `gfx936`）配方且不启用 `LIGHTOP_GFX938_DECODE_OPT`。

节点的 socket 网卡、集合通信 IB 网卡、GID、网络插件、设备可见性、代理和 BLAS
路径由部署方提供。未覆盖时，GLOO 继承 socket 网卡，DeepEP 的 ROCSHMEM 继承
集合通信 IB 网卡。配置 Mooncake 后，P、D 两侧的 `MC_TE_FILTERS` 都取本节点的
`--disaggregation-ib-device`，FP8 也用它设置 `MC_ALLOWED_IBV_DEVICES`。
W4A8 复用 `NO_PROXY` 作为 `no_proxy`。这些派生值标为 `auto`。
W4A8 使用同一份 compressed-tensors 权重，显式要求 W4A16 时启动报错。
未配置的其他设置沿用所属运行库的默认行为。

## HY3 Channel W8A8 的启动配置（candidate）

HY3 使用与 GLM-5.3 相同的包内 YAML 机制，支持官方模块入口、`sglang serve`
及现有 `python3 -m hcu_sglang` 入口。自动选择只覆盖本地 HY3 Channel W8A8、
单节点 FA3 的两类组合：原有 TP8/DP8、DeepEP auto、DP attention/DP lm head、
NEXTN；以及 TP8 的 INT8 无 NEXTN、FP8 NEXTN 且关闭 radix cache。

| 文件 | 对应配方 | 关键差异 |
|---|---|---|
| `hy3-fp8-tp8-dp8-e4m3.yaml` | 原 TP8/DP8 FP8 | FP8 专家=1、融合 RoPE=1、vendor FA、HCU KV 布局=1 |
| `hy3-int8-tp8-dp8-e4m3.yaml` | 原 TP8/DP8 INT8 E4M3 | FP8 专家=0、融合 RoPE=1、vendor FA、HCU KV 布局=1 |
| `hy3-int8-tp8-dp8-e5m2.yaml` | 原 TP8/DP8 INT8 E5M2 | FP8 专家=0、融合 RoPE=0、vendor FA、HCU KV 布局=1 |
| `hy3-int8-tp8-e4m3.yaml` | S7 TP8 INT8 | AITER MoE=false、融合 RoPE=0、W8A8 方法=2、vendor FA、HCU KV 布局=1 |
| `hy3-int8-tp8-e5m2.yaml` | 10.8 TP8 INT8 | 与上行计算开关相同；KV 类型由命令指定 |
| `hy3-fp8-tp8-nextn-e4m3.yaml` | S7 TP8 FP8 | AITER MoE=1、融合 RoPE=1、NCCL all-gather 同步 batch、vendor FA、HCU KV 布局=1 |

六份配方均显式选择 vendor 与 HCU KV 布局；两份 E5M2 配方还需配套 HY3 Adapter
运行适配中的 FA3/E5M2 检查修复。这些是配方配置，不改变 Plugin 全局 layout 默认值。
环境变量、外部配置、自动规则及默认值继续按四级优先级解析。包内配方的值记为
`config`；自定义完整配置优先于自动配方，不合并遗漏项。旧的
`SGL_CHUNKED_PREFIX_CACHE_THRESHOLD` 显式覆盖仍兼容，正式名称优先。
队列、拷贝和通信值通过启动时重新执行 Python 生效；机器路径、显卡分配、
网络和 sysctl 不写进模型配方。

本扩展复用已合入的 Adapter PR #162 的启动配置基础；示例、配置 UI 操作和验证边界见
[HY3 启动说明](../examples/hy3/README.md)。本次不新增用户环境变量，保留原
配方的 `SGLANG_ENABLE_SPEC_V2` 遗留值，实际 NEXTN 行为仍需运行验证。

TP8 INT8 的 `W8A8_SUPPORT_METHODS=2` 由 Plugin 的
`layers/quantization/compressed_int8.py` 读取。TP8 FP8 保留原脚本的
`USE_DCU_CUSTOM_ALLREDUCE=1`，当前核对的 Adapter/Plugin 源码未发现该名称的
读取点，因此传入该值不表示已启用旧版自定义 AllReduce。配方不替换通信实现。
两份 TP8 INT8 脚本原有的 `amdsmi` 动态库路径由部署环境提供，不在 YAML 中
写死 Python 3.10 的安装目录；如该环境需要，启动前仍须设置相应 `LD_LIBRARY_PATH`。

## 全量变量表

| 变量 | 默认 | 自动规则 | 说明 |
|---|---|---|---|
| `HCU_VLLM_SPARSE_INDEXER_IMPL` | stock | —（candidate，默认不注册） | vLLM 0.33/gfx936 C4 indexer：native 经公开 OOT 调用官方 logits/top-k；query/weights 同步打包，长度取官方 host metadata，无 GPU 长度读回。正式配置为 `ops.vllm_sparse_indexer: native`；快关 `HCU_DISABLE_OPS=vllm_sparse_indexer` 优先。启动后改变策略须新进程；模型/安装态门禁未闭环，见 [C4 接缝](frameworks/vllm033-sparse-indexer.md)。 |
| `HCU_VLLM_MHC_IMPL` | stock | —（candidate，默认不注册） | vLLM 0.33/gfx936：torch 经公开 OOT 调用官方 pre/post + IR RMS；post/head 类保持官方。启动期选择；改变已注册策略须新进程。`HCU_DISABLE_OPS=vllm_mhc` 优先恢复原始官方路径，该诊断回退不代表已知失败的 TileLang 通过。 || `HCU_JIT_FP8_FFI` | 1 | HIP 宿主安装 | generic/v2 分组量化及 DSV4 silu-mul JIT 的 FFI 存储兼容。仅将 e4m3fn 输出零拷贝 view 为 uint8，保持输入、scale、dtype 选型、原 factory 及已有 cache/别名，不改写源码。显式 0 在启动时跳过安装；已安装后不提供运行期撤销。 |
| `HCU_ADAPTER_HOST` | auto | 启动命令（`python -m` 的模块名、console 名）/ 父进程继承 / 已加载模块 | 自动分发宿主桥：只有以宿主身份启动的进程才装桥，已安装哪些包不参与判定。`sglang`/`vllm`/`deepinfer` 显式固定，`none` 禁用。裸 `python`、`pip`、`pytest`、自写脚本和工具没有启动线索，行为与未装 adapter 相同（不装桥、不打日志、不加载 torch），需要桥时显式设置。父进程的选择经 adapter 私有键传给 spawn 子进程，正常部署无需设置。 |
| `HCU_ADAPTER_VLLM_REQUIRED_EXTENSIONS` | 空（不请求） | —（显式启动断言，不按硬件/wheel 自动推断） | vLLM 必选 extension **entry-point 名**，逗号分隔、大小写敏感；缺失或失败阻断。启动前设置，非运行期快关；经 REGISTRY 解析，正常 HOSTvllm/auto 的 common 启动汇总标记 `explicit`；HOSTnone 直接 general-plugin 不自动汇总，诊断用 `hcu_env.resolve` 查看值/来源。 |
| `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES` | 空（不请求） | —（显式启动断言，不自动启用 provider） | vLLM 必选 capability 名，逗号分隔；缺失、失败或歧义阻断。空白不请求；空元素/名字内部空白在任何注册前拒绝。规则详见 [required startup](frameworks/vllm-required-extensions.md)。 |
| `HCU_DISABLE_OPS` | 空 | —（快关只应显式） | 快关总闸，逗号分隔：`mamba_state_scatter`（启动时保留上游 grid；须新进程）、`aiter_ar`（拒用→NCCL 回退）、`aiter_fa`（调用时报错）、`qsa_mqa`（BoltOPs 回退 Torch reference）、`w4a8_contiguous_gemm`（启动时跳过可选 COV5 ABI 接入）、`gdn_verify`（启动时保留上游 verify）。HY3 还支持 `prefill_graph_driver`（启动时跳过可中断 prefill 图的 HIP 流查询适配）、`nextn_idle_metadata`（启动时跳过为空闲 NEXTN 输入补齐缺失的 `kv_indptr` 字段）；两项均须在新进程启动前设置。vLLM 支持 `vllm_sparse_indexer`、`vllm_mhc`，DeepInfer 支持 `deep_ep`、`worker.runtime`、`deep_gemm`、`flash_attn.cute.interface._flash_attn_fwd`。见[快关注册表](../hcu_adapter/kill_switch.py)。 |
| `HCU_PLATFORM_SEMANTICS` | cuda | —（§0.5 拍板路线，platform_seam.py 桥） | sglang 平台判定语义：cuda=上游 `is_cuda/is_hip/is_cuda_alike/platforms` 统一回 CUDA（新模型天然走 CUDA 分支），外加 is_flashinfer_available=False、external-event 关、CUDA 版本特性门 False、FP8_E4M3_MAX 重算 fn(448)；硬件层（torch.version/triton/vllm/kernels 选核）保持 HIP 真值。hip=legacy 适配路线（降级调试 / A-B 对照） |
| `HCU_ADAPTER_DUMP` | 空 | —（排查只应显式） | 启动时落 runtime dump：每个 catalog 算子的活跃实现、安装来源（seam/rebind/text-patch）、env 生效值+来源。`=路径` 写 JSON 文件（归因脚本与配置级二分消费），`=1` 打进启动日志。规约见 docs/governance.md |
| `HCU_ADAPTER_LOG` | 空 | —（排查只应显式） | `hcu.adapter` logger 级别：默认 WARNING——安装链的"已安装/已路由"确认行静默；环境行、每算子表与服务级状态行每服务只打一次（顶层进程，spawn 子进程不重复），各进程自己的拒绝、回退、失败、冷缓存类报告照打；`=info`/`=debug` 显式放开（逐进程排查，子进程也补打摘要与状态行）。WARNING+ 始终传播；宿主配置日志之前，adapter 行自带 `[时间]` 前缀直写 stderr。规约见 [governance.md](governance.md) §4 |
| `HCU_JIT_PROGRESS_LOG` | `/tmp/hcu_jit_progress.log` | l1_gpu_gate.sh 每轮自动设 `/tmp/hcu_jit_progress.<pid>.log`（并发 gate 不互串） | JIT 逐颗编译进度期刊（`=""` 关闭）：`hcu_adapter/jit_build_log.py` 包上游 `ninja.build`，每颗**真实**编译（缓存命中不进此路径）向 stderr+journal 各出 `compiling/built/FAILED` 一行（FAILED 后调用侧重试会再记一对）；gate 心跳每 60s tail 此文件——journal 持续推进=在编译、冻结=楔死，日志可辨（2026-10-20） |
| `HCU_NCCL_TOPO_GUARD` | **1（默认）** | 失配才动（box16 2026-10-25） | NCCL_TOPO_FILE 卡数/本机 PCI 地址失配守卫（`nccl_topo_guard.py`）：镜像预设全卡拓扑 XML 而可见卡为子集（`HIP_VISIBLE_DEVICES=0-3` 等）时，NCCL 首个集合通信即致命 XGMI 错（could not find GPU 5000，box16 4-proc 实锤）。守卫数 XML `<gpu>` 节点 vs torch 可见卡数：**失配→清空该 env**（NCCL 回退 sysfs 自侦，任意子集皆正确）+一行日志；卡数相等时再检查本机 PCI 地址，外来地址→清空；匹配或判不了→保留。=0 关闭 |
| `HCU_JIT_WATCHDOG` | **1（默认）** | 冷缓存才动（box16 2026-10-25） | 冷 JIT watchdog 地板（`watchdog_cold.py`）：冷容器首捕获 8 rank 全量 JIT 编译风暴超 sglang 默认 watchdog 300s→SIGQUIT 杀树（box16 冷启 16 并发首请求实锤）。TRITON_CACHE_DIR/TORCH_EXTENSIONS_DIR 文件数均 <200 判冷；冷且用户未显式给 `--watchdog-timeout`（值=300 默认）时抬地板到 **1500s**（box16 实证装得下编译风暴）；**显式值恒赢**；种子 warm 盒不受影响。=0 关闭 |
| `HCU_TVMFFI_WARMUP` | **1（默认）** | 冷缓存才动（nmz26 2026-10-26） | tvm-ffi dlpack 首编自递归 breaker（`tvmffi_warmup.py`）：冷缓存下 tvm_ffi 首次 import 派构建子进程，子进程继承 PYTHONPATH 重进 sitecustomize → 桥 eager import 链（dsa_topk_v2→xgrammar→tvm_ffi）再派子进程 → 自递归堆积（bootstrap §3 的 122 进程/50 分钟案；nmz26 dsv41f 冷容器 2026-10-26 复现，签名=每 ~30s 孵一个新 python3、各烧 ~30s import 后阻塞）。sitecustomize 前部（先于 dsa_topk_v2 等重桥）探温 `~/.cache/tvm-ffi/**.so`，冷则 flock 排他（TP spawn 风暴单构建者）+ 剥 PYTHONPATH 亲跑 tvm_ffi 自带构建脚本（bootstrap §3 自动化）；加载器仍要自派子进程时窗口内 Popen 包装注入干净 env 物理断路。=0 关闭（调试层） |
| `HCU_W4A8_MOE` | **w4a16（发布分支默认）** | CT MoE | `native` 保留 checkpoint 的激活量化并交由现有 scheme 分发；缺少 W4A8 支持时明确失败，不代表已提供 W4A8 内核。`0` 关闭桥；`w4a16` 为旧部署的兼容降级，仅供非 W4A8 验收场景；`heal` 保留旧的缺失 Linear 桶修复。本次 GLM-5.3 W4A8 必须使用 native。 |
| `HCU_DSV4_WQKV_SCALE` | **1（默认）** | dsv4 融合 wqkv_a 且 CT int8 scale 才动 | 运行时扩展原加载函数的两处 `str.endswith` 参数为 suffix 元组，补齐 q/kv 的 `.weight_scale`；保留社区原字节码、过滤/配对/异步加载逻辑和已有方法别名，不读写或重编译 `deepseek_v4.py`。防止 CT INT8 per-channel scale 被丢弃后以未初始化 scale 反量化。=0 关闭安装；关闭 wqkv 融合不是量化方案的替代修复。 |
| `HCU_WNA16_CHANNEL_MOE` | **1（默认）** | channel-int4 才动（box16 2026-10-25） | channel-wise int4 MoE 改写（`wna16_channel_moe.py`）：compressed-tensors pack-quantized `strategy=channel`（group=-1，如 DeepSeek-V4.1-Flash-INT4）经 WNA16TritonMoE 给出 `block_shape=[0,-1]`，树上 triton invoke 的 gptq 反量化分支只在 `block_shape[1]>0` 走，u8 packed 权重直落普通 kernel 的 `tl.dot(bf16,u8)` 编译期炸（首中=decode 图捕获，服务起不来）。channel≡整行一组的退化 group-wise：改写 `block_shape=[0,max(K_up,K_down)]`（两 GEMM cdiv==1，scheme 转置后的 [E,N,1] scale 直配）→ 数值等价、零权重转换、capture 安全。仅命中 `use_int4_w4a16` 且 group≤0 的调用面；fp8/int8/分组 int4/bf16 不动；=0 还原 stock |
| `HCU_AITER_AR` | auto | gfx93\* 且检测到**旧版** aiter（`aiter.ops.triton.custom_all_reduce`）→ 自动拒用（图重放损坏，1eb038d）；新版 `aiter.dist` GraphSafe 类已过全套压测 → 自动允许 | TP all-reduce 的 aiter 档开关（2026-10-18 路由更正后语义）：auto（默认）随检测；=1 显式夺回（压测先行：`pytest tests/vendor/test_allreduce.py`）；=0 显式拒用 → **纯 NCCL fallback**。（自家 custom AR 已于 2026-10-19 除役删除：R-01 定罪 + R-13 #1 改判废弃，aiter 压测全绿后无需修复，`HCU_TRITON_AR*` 四键随之撤销） |
| `HCU_SPEC_LOC_SAFE` | **1（默认）** | 化 | spec-decode KV 位置安全路由：把 sglang `mem_cache/allocation.get_last_loc` 重绑纯 torch 变体——stock 在 is_cuda 平台语义下走 `get_last_loc_triton`（树内注释自证 HIP 混合位宽误编译，EAGLE+page_size>1 产生越界 last_loc）。2026-10-17 实测：GLM-5.3 MTP 下能让 Berlin 转逐次确定，但**不治本**（accept 仍 0.02、输出仍错——结构性缺口在 das 的 srt spec 补丁族，见 plugins.md P1）。=0 还原 stock 分发 |
| `HCU_SPEC_H2D_PIN` | **1（默认）** | 化 | spec-decode KV-lens 使用 Torch 管理的 pinned CPU 分配与异步 H2D；私有函数运行时桥保留已有别名，不改写 `eagle_utils.py`。不再使用固定深度 ring；pin 分配不可用时记录告警并回退社区 pageable 行为。=0 关闭安装 |
| `HCU_MQA_LOGITS_IMPL` | **triton（默认，2026-10-18 R-13 #4 晋级）** | 化 | DSA indexer paged-MQA 实现档：**triton**=自研 triton 档（`mqa_logits_triton.py`）——**production 默认**：臂随 `HCU_DSA_PRESHUFFLE` 同一开关（默认交错=生产布局）；fp8-e4m3fn 位级解码+fp32 累加+页程序早退（64K 窗口下 ctx 外页两次标量载即返）；对金标准**精确**（rel=0.0、topk 全对，SetKAndS 交错/行主序/fused_store 三 writer 臂）、解码形状 N=8/窗口 64K **13.2× 快于 emu-vec**（0.19 vs 2.52ms）；R-02 validated → serving A/B（四门绿+马拉松 0/20+长文对，解码 +9% 短/+4% 长）→ 2026-10-18 R-13 #4 晋级翻默认；哨兵 tests/kernels/test_mqa_triton_gfx938.py（含修复后 emu 交叉验证）；**vec（=显式 opt-out）**=全窗口单遍双 bmm（gather→`sT=kg@qᵀ`→`row=sT@wᵀ`→×sc→mask；H 收缩在 GEMM fp32 累加器内完成，**大操作数永不转置、(N,H,T) 永不 fp32 物化**——两者在 DTK 图 replay 下各有 ~124ms/核崖（eager/standalone 小图无恙；loop 按 2048 tile 走小张量快路径故无恙）；N≤`HCU_MQA_VEC_MAXROWS`(32) 才走，prefill 大 N 自动回落 loop）；**loop**=(64,2048) 双层 tile 循环参考实现（曾占 decode 图节点 23.9k 的 72%，=loop 可回归对照）。战果（2026-10-17）：图节点 -84%、hipGraphLaunch API p50 540→21.6ms、单流 2.3→3.50 tok/s。**2026-10-18 R-02：vec/loop 池解包修正为页级+交错感知**——writer 普查（writer census）：GLM-5.3 走 IndexerKPool（kpool=4，独立类、不走 base store/fused_store），池由 kpool 写族（`kpool_softmax_rotate_write_cache` 等，stock triton gfx938 div-4 bug→`kpool_write_emu`）+SetKAndS 在 adapter 强制的 preshuffle 门下写入=**16-tile 交错 k+页尾 fp32 scale**；prefill gather（`_kpool_cache_k_offsets`）同序读**一致无辜**；旧行级 132 字节分裂使 k 每 slot 错位+scale 读到 k 字节——**生产解码 DSA top-k 一直确定性错误**（真实 writer 池对拍 rel=nan；锚点对 topk 不敏感未暴露）；`HCU_DSA_PRESHUFFLE=0` 切行主序臂（=kpool=1/fused_store 世界；PS=1 字节不变））；**vendor**（R-02 终裁取证档）=deepgemm 轮 `paged_mqa_logits` 直调（mqa_vendor.py 桥）：布局=行主序 k+页尾 64×fp32 scale=**kpool=1 世界同构**（kpool 模型需池重排）；**轮子 bug 定罪——q/k 负值 fp8 字节被钳为 0**（logits=Σw·max(q,0)·max(k,0)·s 四位小数拟合，真实数据 rel~3 垃圾），待 DTK 修复（deepgemm 2.1.0+dtk2604）；catalog 档 broken 选配即拒；双事实哨兵 tests/kernels/test_mqa_vendor_gfx938.py（正数据精确+带符号失配两钉） |
| `HCU_MQA_EMU` | 0 | gfx93\* 自动开（aiter MQA 核硬断言 gfx942/950，gfx936 无 fp8、gfx938 暂仍被门挡）；DTK 放开门槛后 gfx938 分支转自动关 | paged/ragged MQA logits 的 torch 模拟；显式 0/1 覆盖 |
| `HCU_FA3_EMU` | 1 | — | fa3 attention backend 的 torch 模拟（`sgl_kernel.flash_attn`）：开=设 `SGLANG_USE_SGL_FA3_KERNEL=1` 并放行 `_is_fa3_supported`（HIP 上原样必 raise/落 fa2 坏 wheel）；=0 回上游行为。fp8 KV（descale）与 fp8-q 路径已含 |
| `HCU_FA_IMPL` | auto | — | FA3 的 `auto` 在宽窗路径使用 PyTorch。`triton` 为支持的分页缓存和变长预填充启用 Triton，`vendor` 为支持的短窗启用 DTK wheel。单查询 `only_qv` 和稀疏 FlashMLA 另受 `HCU_DSA_SPARSE_TRITON` 控制。`emu` 选择 PyTorch，并关闭这两条稀疏 Triton 路径，除非显式设置 `HCU_DSA_SPARSE_TRITON=force`。 |
| `HCU_LINEAR_ATTN_GDN` | auto | — | GDN/gated-delta-rule 线性注意力档位：auto|triton=上游 triton fla（现状）；**aiter=aiter CK 核路由**（fwd_h 状态递推 blockdim64 + packed decode 同契约直换绑，K=V=128；门禁 6/6 双卡型：gfx936 逐位、gfx938 深积累 fp32 次序差带宽内；Qwen3.5-27B TP4 e2e 四锚点全对；fwd_h 稳态 1.3-1.9×，decode 非捕获态 ~1.0×）。注：SM90 上游会把 GDN prefill 默认翻到 flashinfer——adapter 已 deny `flashinfer.gdn_prefill/gdn_decode/gdn_kernels` 让 default 回 triton。**GDN e2e 配方**：`--disable-radix-cache`（bw7 cargo 1.75 缺口）+ **`--cuda-graph-bs-prefill 4 8 32 128 512 1024 2048 4096 8192`**（prefill graph 捕获 OOM 根因=默认 58 桶表 ×GDN 状态池预算不够，显式稀疏桶列即解，勿用 --disable-prefill-cuda-graph——9 桶全 graph 配置实测起服+锚点对；mem 0.45 是混合池下限附近，0.42 会配不出 mamba 池） |
| `HCU_LINEAR_ATTN_GDN_VERIFY` | auto | 已验证的 DTK2610 构建在 gfx936/gfx938 的 packed BF16 H8/HV24、draft4、连续 FP32 state/snapshot 上自动选 AITER Triton。其余契约走上游。 | `triton` 显式回退至上游，`aiter` 手动选择 AITER Triton。`aiter_hip` 显式启用 `aiter.sglang_fused_sigmoid_gating_delta_rule_update`，适用 gfx936/gfx938、packed H8/HV24、H16/HV32 或 H16/HV48、BF16 QKV、K=V=128、draft4 及连续 FP32 state/snapshot 的 VERIFY。该候选路由的 batch 由输入和状态池决定。Qwen4 的 H16/HV32 按 TP4 均分为每卡 H4/HV8 时，`auto` 和 `aiter_hip` 均走上游。部署时可在启动前设置 `HCU_LINEAR_ATTN_GDN_VERIFY=triton` 固定使用上游实现。其他契约走上游。`HCU_DISABLE_OPS=gdn_verify` 在启动时优先关闭。接线保留原函数对象和缓存别名。provider 执行后的异常直接抛出，避免再次写入快照。 |
| `HCU_DSA_PRESHUFFLE` | 1 | — | DSA aiter-preshuffle 路径；=0 回 legacy page_size=1 |
| `HCU_DSA_PAGE_SIZE` | 空 | CLI `--page-size` 等效优先 | DSA page_size 覆盖，须为 index_kpool 倍数 |
| `HCU_SLIMQUANT` | 1 | —（方法按 checkpoint 的 quantization_config 自选，非该格式则不激活） | slimquant_w4a8 注册；=0 隔离排查用 |
| `HCU_RMS_NORM_IMPL` | triton | —（显式选择，通用默认不变） | plain rmsnorm 档位：triton\|aiter(rmsnorm_forward 桥)\|lightop\|torch。lightop 使用公共 BF16 RMSNorm（输入/输出别名 `out.data_ptr() == input.data_ptr()` 时经临时缓冲拷贝回写），其他 dtype 和 Gemma 使用 Triton；GLM-5.3 配方显式选择 lightop 以对齐原生舍入。residual 变体使用 `HCU_FUSED_ADD_RMS_IMPL`。 |
| `HCU_FUSED_ADD_RMS_IMPL` | auto | —（lightop 档已过 parity+cuda-graph 门禁 2026-11-03，但 perf 0.76x 慢于 triton——默认保持 auto=triton） | fused_add_rmsnorm/gemma 变体后端档位：=lightop 显式启用 vendor 档（lightop.fused_add_rms_norm/gemma_fused_add_rmsnorm 原地核，fp32 累加同 triton 数值契约，校验同 dtype/同设备/weight 连续，一次异常即降级 triton；A/B：`tests/tools/_lightop_fused_add_ab.py`） |
| `HCU_SILU_MUL_IMPL` | auto | —（auto=triton；lightop 档过契约+图重放压测后 auto 转正） | 及格即转正不让客户改默认值；=lightop 显式启用 vendor 档（A/B：`tests/tools/_lightop_silu_ab.py`） |
| `SGLANG_HCU_EP_BF16` | 0 | 显式 =1 开启 | routed FP4 experts 经社区 FP8 cast 和 128×128 block 反量化转换为 BF16，供 DeepEP BF16 dispatcher；配合 `--deepep-dispatcher-output-dtype bf16`。运行时适配，不写回 `fp8.py`，仅为该方法复制 block 配置，不改变其他层的 checkpoint 配置。 |
| `HCU_DEEPEP_BRIDGE` | 1 | —（签名探测：仅当 deep_ep 是 DTK fork 形 quant_type 且缺 use_fp8 时才打补丁） | deep_ep API 桥：sglang v0.5.21 `low_latency_dispatch(use_fp8=)` 调用形 → DTK fork（`topk_weight` 位置参 + quant_type 0=bf16/2=E4M3FNUZ/3=UE8M0 映射，权重从调用帧兜取）；=0 关闭 |
| `HCU_DEEPGEMM_BRIDGE` | 0 | —（由平台默认设置或 EP 启动显式开启） | DTK `deepgemm`（连写包名）别名成 `deep_gemm`，接入社区 DeepGEMM wrapper。BF16 grouped GEMM 已有合同；FP8 Triton 的 128×128 block-scale 单卡数值/graph 合同见 `test_gemm_fp8.py`，不代表真实 DeepEP 多卡通过。FP8 Triton 关闭时保留未验证 scale 布局转换的响亮拒绝。 |
| `HCU_NATIVE_EXTEND_LAUNCH` | 0 | SGLang、gfx938、BF16 Q/K/V与FP8 KV、64/4 heads、head128、page64 | M3 dense prefill候选；显式1经官方Hook给已有launcher及tile helper提供私有HIP判定，恢复64×64、4-warps及HIP编译参数；官方数学、模型CUDA语义与其他形状保持原路径。不写回社区源码；配置只在新进程启动时接入。 |
| `HCU_TRITON_CONTIG` | 1 | —（随 DEEPGEMM 桥生效） | DeepEP normal/auto prefill 的 contiguous grouped GEMM 用 adapter triton 内核（`deep_gemm_contig_triton.py`，原生 [E,N,K] 权重 + mk-alignment get/set API），替代坏掉的 DTK w16a16 contiguous 内核（2D VMFault/3D 数字错）；=0 退回 DTK 原核仅作对照（会崩）。门禁 `tests/tools/_test_contig_triton.py` |
| `HCU_TRITON_MASKED` | 1 | —（随 DEEPGEMM 桥生效） | 补登记既有 BF16 masked 开关，默认行为不变；使用 adapter Triton 的原生权重布局。显式 0 在桥安装时保留原 DTK packed-weight ABI 包装，仅作诊断对照，不提供运行期撤销。CPU installer 回归见 `tests/adapter/test_deepgemm_env.py`。 |
| `HCU_TRITON_MASKED_FP8` | 1 | —（随 DEEPGEMM 桥生效） | 补登记既有 FP8 grouped masked/contiguous 开关，默认行为不变；使用 adapter Triton 128×128 block-scale 合同，并保持逻辑 scale 布局。显式 0 在安装时保留 vendor 入口与未验证布局的响亮拒绝，不代表 vendor 数值通过。直接内核数值门见 `tests/kernels/test_gemm_fp8.py`，真实 DeepEP 多卡精度仍需验证。 |
| `HCU_FUSED_MOE_IMPL` | auto | auto / aiter / triton | fused MoE（standard dispatch，triton runner 入口 `fused_experts`）先试 DTK aiter `aiter_moe`：块量化(block_shape=[128,128])走 ASM 调优表 `tuned_fmoe_asm_w8a8_group.csv`，通道量化(block_shape=None)走 moe_c 配置；原生 ASM/moe_c 优先。未命中或仅返回 Triton 时，gfx938 上的 AITER `0.1.7+dtk2604.torch2110.2610212257.g57929e` 可对 Qwen4 FP8 SiLU（E=256、K=2048、inter=512、topk=8、128×128 分块）按 M 分七段选 ASM。TP4 按中间维均分后每卡 inter=128，仅采用原生 ASM/moe_c 配置，不套用完整矩阵的分段参数。其余未命中形状回 stock triton 内核（每形状 log 一次）。`aiter`=回退时告警；`triton`=关闭。仅 w8a8 + bf16 激活 + 无 bias/no_combine；deepep runner 不受影响。门禁 `tests/tools/_test_aiter_moe_gate.py`（nmz18 gfx938 rel 0.02-0.04 PASS） |
| `HCU_W4A16_MOE_IMPL` | auto | auto / triton / moe_c / deepgemm | W4A16 MoE（moe_wna16，AWQ/GPTQ-int4 线）专家 GEMM 档：auto=现答 triton（stock MoeWNA16 臂不变）；**moe_c**=aiter 轮 moe_c w4a16 marlin 厂商 GEMM 桥（`hcu_adapter/moe_c_w4a16.py`，box16 dsv41f-INT4 2026-10-26：aiter 对齐→厂商 GEMM1→dsv4 精确 clamp-silu（非 aiter 的 situ softcap）→厂商 GEMM2→sum；探针 parity med 0.0055、M16 全层 1161µs vs triton 8100µs（7×，40 层 ≈ −280ms/步）、capture 安全（无宿主同步、prep 落在 warmup）；守卫=g32 网格（channel 按值复制展开）、gemm1 (K/32)%16==0、N%256、I≥256；轮 gemm2 有 K 律 (K/32)%16==0——I 非 512 倍数时 K 补零 nibble 8 到 512 倍数（2304→2560，数学等价））；**deepgemm**=R-05 桥（`hcu_adapter/w4a16_moe.py`，DTK 轮 masked w4a16 grouped C++ gemm 作专家 GEMM，自管 dispatch/silu/combine 小管线；eager-only v1=捕获/inplace 恒回 triton；接手守卫=无零点对称臂 (q−8)·s、g∈{32,64,128}（载入期一次性扩 32 格）、K%128/I%128/2I%16、qweight=轮 b 格式零转换（marlin repack+scale 展开缓存于权重张量））——链在同一 fused_experts 钩面（moe_c 最外 10.7 → channel 改写 10.6 → deepgemm 10.5 → aiter 10 → stock）；deepgemm 探针 recon rel=0.0022 |
| `HCU_PREFILL_CP` | 0 | —（显式 =1 开启） | prefill 上下文并行（`--enable-prefill-cp --attn-cp-size N --cp-strategy zigzag`）HIP 平台门 + 两处语义补丁：①rope 融合守卫——CP 分块 extend 时本地 token 数 < 全序列 slot 数，HIP 专属融合 rope+KV 写核断言 t==t_slot，slot 数≠token 数即自动降级纯 rope（decode 不受影响）；②`enable_fused_set_kv_buffer` 判定词 HIP 臂补 `not is_cp_active`（上游漏了，CUDA 臂有）——否则模型以为融合 rope 会写 KV 而传 save_kv_cache=False，结果没人写池（输出乱码）。nmz26 Qwen3-30B-A3B attn-cp=2 zigzag 已验（输出与 TP2 基线对齐） |
| `HCU_PREFILL_CP_DEBUG` | 空 | 1 | CP 排查插桩：zigzag 策略各阶段（shard/gather/materialize）校验和日志，定位首个数值坏环节 |
| `HCU_FA_EMU_DEBUG` | 空 | 1 | fa3 emu 每次调用打 q 形状/cu_seqlens/cache_seqlens/校验和（graph capture 期间自动静默） |
| `HCU_AITER_MOE_DEBUG` | 空 | 1 | aiter fused-MoE 桥诊断：=1 时每个早退守卫/命中/回退决策打 warning 日志（定位某模型为何没走 aiter） |
| `HCU_DUMP_LAYERS` | 0 | — | 调试：层 residual 流 dump（`HCU_DUMP_LAYERS_PATH`/`HCU_DUMP_LAYERS_T`/`HCU_DUMP_LAYERS_TOTAL` 落盘与窗口，`HCU_DUMP_LAYERS_ONCE`/`HCU_DUMP_LAYERS_FIRES`/`HCU_DUMP_LAYERS_SAVE` 触发与轮次配置） |
| `HCU_DUMP_INNER` | 0 | — | 调试：L0/L1 xa/xb 张量 |
| `HCU_DUMP_TOPK` | 0 | — | 调试：DSA topk 样本 |
| `HCU_DUMP_MQA` | 0 | — | 调试：MQA emu 调用日志 |
| `HCU_DUMP_INT8` | 0 | — | 调试：serve 态 W8A8-Int8 apply 审计——=1 包 `CompressedTensorsW8A8Int8.apply_weights`，前 N 次调用用纯 torch（per-token 反量化 × channel 反量化权重）重算并记 cos/maxerr 到 /tmp/int8_apply_dump.log（独立 GEMM 探针全过而 serve 端乱码时抓真实进程内调用链） |
| `HCU_DUMP_MHC` | 0 | — | 调试：GLM-5.3-Flash mHC 边界 dump（2026-10-16 定罪役仪器）——=1 包装 mhc_post 融合调用落盘 /tmp/hcu_mhcpost_NNN.pt（`HCU_DUMP_MHC_MAX` 限次）；与 `_mhc_post_torch` 参考对拍定位 z 偏移 |
| `HCU_LAYER_AUDIT` | 0 | — | 调试：逐层前向审计——=1 按类挂 forward 计时/形状日志到 `HCU_LAYER_AUDIT_PATH`（默认 /root/logs/layer_audit.log.<pid>）；`HCU_LAYER_AUDIT_CLASSES` 逗号类名过滤（默认 DecoderLayer,LinearAttention,GatedDeltaNet,SparseAttention,MoeBlock,MLP,Glm5NextModel） |
| `HCU_SWIGLU_CLAMP` | 1 | — | 行为：DSV4 swiglu-clamp MoE 激活路由到 adapter triton（silu_and_mul_clamp，上游无 HIP 臂）——默认开；=0 退回上游路径 |
| `SGLANG_USE_SGL_FA3_KERNEL` | 1（`HCU_FA3_EMU` 生效时 setdefault） | — | 上游原生 env（fa3 可用性旗标）：fa3-emu 桥生效时 setdefault=1 并把 `_is_fa3_supported` 短路为 True，让上游按 fa3 语义调度、实际执行走 emu |
| `VLLM_PLUGINS` | none（sitecustomize setdefault） | — | 上游原生 env：vllm 平台插件 allowlist。unset=None=load-all 且空串值有 import 期竞态（见 sitecustomize 门内注释），hip 门内 setdefault 非空哨兵 none（过滤一切插件）；vllm_hcu 平台插件在本栈会挂死进程（nmz26 dtk26041 实测），sglang 平台经 platform_seam 解析；操作员显式导出永远赢 |
| `HCU_QUANT_IMPL` | auto | 化 | per-token fp8 量化族 vendor 档（R-09③，quant_aiter 桥）：auto=hip+aiter 轮可导入则 aiter——**rowwise 包装 `sglang_per_token_quant_fp8` 在 HIP 上游本就 NameError（`sgl_per_token_quant_fp8` 不存在，group 入口整行快捷分支同踩）=行为还原**；group plain 臂（row-major fp32 尺度）15.1×（4096×8192，尺度与金标准逐位一致、q RTN 命中 99.8%）；scaled_fp8_quant 两 dynamic natives=上游 SGLANG_USE_AITER 同款调用（**static 恒原生**：aiter 轮 kernel 无 clamp，|x/s|>448 溢出 NaN 实证 21%，与原生 clamp 语义不符即裁）；整行 fused silu+quant 臂走 aiter fused（R-09②，7.5×）。异形臂（column_major/tma 对齐/ue8m0/masked_m/非 e4m3/3D 批）恒走上游；aiter 失败 log-once 回退上游。=stock 退回上游原生；production 晋级待 fp8 模型 serving A/B（门禁 tests/kernels/test_quant_aiter_gfx938.py 常驻 L1） |
| `HCU_AR_NORM_IMPL` | auto | 化 | SGLang 融合 AR+RMSNorm：SGLang 的 `auto` 根据 HIP 及既有安全规则（HCU_AITER_AR auto 规则未拒，旧布局图重放损坏史连带拒）选择候选，不检查 AITER 模块文件；vLLM 保留原有模块文件检查。启动时只通过官方 HookRegistry 登记回调，不导入 AITER 通信模块；`initialize_model_parallel` 成功返回后，检查当前设备与 TP 设备一致、真实 TP 通信对象已启用且具有融合接口，再安装融合入口（dispatch=flashinfer 入口→`GroupCoordinator.fused_allreduce_rmsnorm`→aiter `custom_fused_ar_rms`）。通信对象由宿主创建，不重复创建或单独试运行 collective；缺失、禁用或检查失败保留上游路径。每次融合调用仍检查全 TP 组并可回退；dp-attention 在 arm 层即拒（dp==tp 时 attn 边界本无 AR 可融）；=stock 不登记回调全退上游。8rank 探针（nmz26 BW1102，hidden=4096）：fp64 真值 norm 1ulp/residual 0ulp（优于 rccl 3-8ulp）、vs customAR+norm 1.38-2.11×、图回放精确；tp8 serving 实证介入（GLM-5.3 纯 TP 无 dp：216 次融合 0 失败）。文件存在、回调已登记均不代表内核数值或模型精度通过。 |
| `HCU_STATE_SNAPSHOT` | 空 | 1 | R-06 取证仪器（11c7f99）：挂 Glm5NextModel.forward（importlib 惰性包装），fresh prefill 入口 JSONL 记录 kpool 尾缓冲/mamba temporal+conv 的 abs 和与 nz 层数——状态载体排除法取证 |
| `HCU_STATE_ZERO` | 空 | 1 | 上者清零臂：=tail\|mamba\|all\|pages（pages 按 out_cache_loc 推页号，k/v buffer list-aware）——A/B 验证"清掉候选载体后还翻不翻" |
| `HCU_SIDE_PROBE` | 空 | 1 | 图内侧缓冲探针（dd0ec61）：=replay\|eager——捕获期把 fa3-emu 每调用张量 copy_ 进预分配侧 slab（拷贝入图，replay 重执行），读图 replay 真值（forward hook 不可 hook replay） |
| `HCU_KDA_PREFILL_IMPL` | **fork（hip 默认，2026-10-18 转正）** | 化 | GLM-5.x KDA prefill（chunk_kda，42 层）内核选择：**fork**=vendored sglang-das `fla/hcu` triton（对拍 emu cos 0.99999/终态 0.999995，快 473-1009×；beta 约定=v0.5.21 后端已激活直通，GLM 4 维 gate 即已激活；10-16 serving 翻转已归因 **custom AR** store 序 bug（160 臂 A/B：custom 60/100 vs 非 custom 1/60），10-18 宿主复位后干净复验转正：双 fork 锚点 4/4+马拉松 0/20+长文 4972 tok 对）；emu=顺序 torch 步进（=emu 退路，T=2048 要 414ms）；stock=官方 v0.5.21 内核（gfx938 Aqk 全错，红门 tests/kernels/test_kda_chunk_gfx938.py 常驻）。旧键 `HCU_KDA_PREFILL_EMU=1` ≡ 本键 =emu |
| `HCU_CONV1D_IMPL` | **fork（hip 默认，2026-10-18 转正）** | 化 | KDA causal_conv1d_fn（prefill varlen）+ causal_conv1d_update（decode 每步）内核选择：**fork**=vendored sglang-das hcu triton（对拍 emu cos 0.999996+/conv 状态位精确相等；fn 16.4×、update 4.3×，spec-decode 旗标臂原生支持；污染态 9-10/20 翻转观测作废（KFD 坏态数据），10-18 干净复验 conv-only 臂 0/20+Tokyo+长文对）；emu=torch 步进（=emu 退路）；stock=官方内核（update cos 0.26 / fn 初态臂死，红门常驻）。旧键 `HCU_CONV1D_{UPDATE,FN}_EMU=1` ≡ 本键 =emu |
| `HCU_KPOOL_WRITE_EMU` | 0 | — | DSA kpool 指数 K 缓存三写内核（softmax_rotate/decode_update/scatter）的 torch emu。内核复核在 (pages,8448) 2D buf 上健康（此前 ÷4 误判是 probe 侧自造 (pages,64,1,384) buf 使 shape[1]=64 被当页字节数的陷阱），默认直通 triton；留作回归 watch |
| `HCU_KPOOL_READ_EMU` | **1（GLM-5.x DSA 默认）** | 化 | index-K 缓存 gather 读（GetKAndS.aiter）走 torch emu：aiter `cp_gather_indexer_k_quant_cache`（preshuffle 臂）在 gfx938 非法地址访问/输出零——第 5 坏内核，不修则 prefill topk 的 K 读全零。emu 与写侧同 16-tile 映射（roundtrip 全等，tests/kernels/test_kpool_write_gfx938.py）。=0 退回 aiter 内核 |
| `HCU_DSA_SPARSE_TRITON` | 1 | — | HIP 上的单查询 `only_qv` 分页路径和稀疏 FlashMLA 使用固定 16 路分片、FP32 累加（单 KV 头，BF16/FP16，值宽 512）。默认让位于 `HCU_FA_IMPL=emu` 和 `hcu` 插件。`SGLANG_PLUGINS` 未设或为空时自动发现插件，`none` 禁用自动发现。`0` 回退 PyTorch，`force` 跳过上述两项让位判断。形状或参数不支持时仍回退。 |
| `HCU_TILELANG_MHC` | 1 | — | HIP 上按显式启用的 `SGLANG_OPT_USE_TILELANG_MHC_PRE` 和 `SGLANG_OPT_USE_TILELANG_MHC_POST` 分别适配 Wave64。前处理包含 Sinkhorn，支持的投影默认固定 32 路分片。`HCU_ORDERED_TP8_BF16_REDUCE=1`（含 `glm53_block_fp8_determinism=fixed`）允许两处适配。默认让位于显式选择或自动发现的 `hcu` 插件，空串仍自动发现。`0` 关闭桥接，`force` 跳过本桥接的开关和插件判断。上游分发、跨层融合与后续插件仍可选择其他路径。 |
| `HCU_MHC_UNFUSE` | **1（GLM-5.x mHC 默认）** | 化 | GLM-5.x mHC 层边界融合（attn→FFN 段 fused `mhc_post_pre`）禁用：`is_cross_layer_mhc_fusion_enabled()` 只查 `SGLANG_OPT_FUSE_MHC_POST_PRE` / USE_TILELANG_MHC_{PRE,POST}（默认全 True）**不查 is_hip** → gfx938 上每层跑 aiter triton fused mhc_post_pre，其 FFN 段 h_post 与 `_mhc_post_torch` 参考同输入对拍 z 偏移 +0.5~+5（hc_pre/hc_post runtime dump 实锤）→ 逐层污染 mHC 残差流 = GLM-5.3-Flash 词汤主因（第 6 坏内核）。hip 下默认强制 `SGLANG_OPT_FUSE_MHC_POST_PRE`=false 分开调用 hc_post 和 hc_ffn_pre，各自按后端开关分发；=0 恢复融合 |
| `HCU_MHC_EMU` | 0 | — | **无效操作（保留防呆）**：原想 emu hyperconnection.py 的 fused_hc_mix/hc_combine，但 glm5_next 实际消费 `kernels/ops/layernorm/mhc.py`，这两个包夹无调用方；mHC 真正的坏点是融合门控不查 is_hip（见 `HCU_MHC_UNFUSE`）。设 1 无任何效果 |
| `SGLANG_DISABLE_DSA_INDEXER_FUSION` | 0 | **GLM-5.x DSA 启动配方显式 =1**（见下） | 上游原生 env。GLM-5.x indexer Q 走 V3.2 `[rope|nope]` 布局融合核（fused_q_indexer_rope_first_quant），上游仅 CUDA 实现（docstring 写明 CUDA only，HIP 无臂，`_is_hip=True` 救不了）→ graph 捕获期 JIT 炸。=1 走 unfused（分离 rope+act_quant+分存，HIP 专家原路径） |
| `SGLANG_MOE_CONFIG_DIR` | 空（走包内 configs/） | — | fused-MoE triton 调优文件目录（上游 env 正门）。无 HCU 命名 tune 文件时 adapter 的 moe_config_guard 把超 64KB LDS 的 tile 就地 clamp（BN=BK=64/stages≤2；gfx93x 硬限 64KB，NV 兄弟默认 tile 72KB 直接 OutOfResources）；此目录供后续正式 tuning 产物落位 |

## 平台 runtime env（非 adapter 键，不在 hcu_env 注册表）

cookbook（`inference-cookbook-das`，团队同级仓库）glm-5.3 配方的 sglang
export 块里有一组 DTK/HIP runtime env。graph 发射相关项与我们的 decode
瓶颈直接对口，2026-10-16 在 nmz26 TP4 完成三轮 A/B，**结论：机制坐实、
官方文档背书的 env 两个变量在本栈（dtk26041）全部失败，不要启用**——

| env | 文档默认 | A/B 结果（2026-10-16，nmz26 TP4） |
|---|---|---|
| `ROC_AQL_QUEUE_SIZE` | 16384 | =131072：吞吐零变化（2.30 vs 2.34 tok/s）+ **贪心非确定**（Berlin 两轮不一致；对照组逐字复现）——两次独立重启复现 |
| `HIP_USE_GRAPH_QUEUE_POOL` | false | =1：吞吐零变化（430ms/步）+ **贪心非确定**（Tokyo 三轮两绿一红数字垃圾；Berlin 恰好基线签名） |
| `HIP_GRAPH_ACCUMULATE_DISPATCH` | **true** | cookbook 设 =1 实为**无操作**（默认已开）——此前"三件套"A/B 的唯一有效变量就是队列扩容 |
| `HIP_GRAPH_USE_CMD_CACHE` | **1** | 同上，默认已开，无操作 |

**关键修正**（据 DTK 官方文档
`dtk.sourcefind.cn/docs/runtime/zh/latest/runtime-api/env_variables.html`）：
三件套里两个 graph 开关默认即开，故三轮 A/B 实际只动过队列容量与队列池
两个变量——各自独立引入非确定性，判定 dtk26041 的队列扩容/graph 队列池
路径数值均不安全。

**机制证据链（用户 trace 分析 + 4×chrome trace 复核）**：
① `hipGraphLaunch` API 单次 p50 ≈ 540ms、11 次占满 5.3s 采样窗（每图
≈24k kernel；注意 graph 并行默认 4 流 × ~6k 包 < 默认队列 16384，"队列
撑爆"的朴素解释不成立，API 自旋的真正瓶颈在 runtime 提交路径）；
② rank0 短板：TP1-3 nccl 各烧 2.5s/窗（p95 17.8ms）纯等 TP0（TP0 nccl
仅 0.17s）。候选账（2026-10-21/22 nmz26 V4.1-Flash dp8ep8 实测推进）：
`HIP_GRAPH_LARGE_LAUNCH=1` **已测=无操作**（bs16 dspark 1090ms/步 vs 基线
1085ms，monster 拍逐拍同形、宿主 hipGraphLaunch 36.7ms 不变——疑该 DTK
build 未读此键；recipe 已摘除）；`DEBUG_HIP_FORCE_GRAPH_QUEUES`（graph
并行流数，文档注明与队列池配合）、`GPU_MAX_HW_QUEUES`（默认 27/进程/设备，
非我们瓶颈）未测；`HSA_KERNARG_POOL_SIZE=8388608` **排队中**（nmz26 实验
两遭 co-tenant 抢卡，脚本已备）。
trace 存证：容器 `/root/logs/prof_torch/1792113313*.trace.json.gz`
（Perfetto 可开）。后续走 docs/plugins.md P9 的 DTK 提报路径。cookbook
同块其余（`HIP_KERNEL_BATCH_CEILING=100`
等）未测；块里的 `SGLANG_*` 旗标属 sglang-das 0.5.18 fork 专属功能
（P1/P2 范畴），我们官方 v0.5.21 栈不设。

**拍（beat）定性推进（2026-10-21/22 夜，V4.1-Flash dp8ep8+dspark bs16 20+10 步
8-rank trace + 消融链）**：步内瓶颈不是提交路径（宿主 36.7ms/图、设备空转仅
15%），而是**图内大同步的确定性等待拍**——每步 5-6 拍、每拍 ~116ms、拍距
均匀 ~182ms、逐拍落点跨步稳定（±3ms）；拍内"被拉伸核"名字随机（markov/
copy/quant/gemm/nccl 都中过）= 谁先消费未到的跨 rank 缓冲谁吃等待；
**跨 rank 对齐（TP0/1/4 绝对时间）拍窗一致到 0.1ms=全 rank 同时停**，非某
rank 慢（skew 会抖、此拍不抖）；dspark 拍数 6≈块大小 5+验证 1（每阶段一次
大同步），无 dspark 2 拍（81+55ms）同机制。markov 采样核本体 µs 级小 grid
（markov_sample.py triton，rows×~16 parts），118.1ms 全是等跨 rank partial
gather。旁证：图内 nccl 8KB allreduce 微基准 33µs（快）、逐层 allgather_vec
均值 ~550µs（快）——拍是**每步少数几次 logits/lm-head 级大同步**固有的。
吞吐账（未 profiled 日志）：裸 decode 7.33 tok/s/rank（273ms/步）与 profiled
268ms 一致=拍非 profiler 伪影；dspark ~7.3 tok/s/rank 与裸 decode 每 token
持平（步 3×慢但每步 ~3 token）——**拍杀死前 dspark 无净收益**。trace 本地
`prof_dsv41f_dec20/*.trace.json.gz`（ll_*=LARGE_LAUNCH 轮）。附：profiler
`num_steps` 自动停 + trace 导出后服务器必崩（kill_process_tree，两次同签名，
22:21/23:49）——迭代判决改用免 profiler 日志吞吐。

## R-08 回仓盘点表（2026-10-18 落地）

PM 预分类（2026-10-17 扫 cookbook + `_launch_`/`_test_` 脚本，18 变量）→ 本表为逐行去向账本。
出现次数为盘点时点值。

### A 类：platform seam setdefault（已落地）

| 变量 | 次数 | 去向 | 理由 |
|---|---|---|---|
| SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python | 31 | seam（`platform_seam.platform_env_defaults`） | rust TreeCore 无 HCU 预编译扩展，python core 是平台事实 |
| HCU_DEEPGEMM_BRIDGE=1 | 13 | seam | DTK deepgemm 桥，gfx936 EP-LL + gfx938 GLM 线双验 |
| SGLANG_RUST_BUILD_MODE=never | 4 | seam | 与上条同源（构建机制同一开关族） |
| SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=false | 4 | seam | 本栈非对称 TP 布局必误报 |
| SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 | 2 | seam（R-04 阶段一，35037be） | AOT 轮子纯启动税；boot 6:02→3:57 |
| **HCU_AITER_AR=0** | 12 | **改判不落** | hcu_env auto 规则已是正确默认（旧布局拒/新 GraphSafe 放行）；手敲多系 auto 规则就绪前的历史产物 |

语义钉：`tests/adapter/test_platform_env.py`（填充/显式覆盖赢/幂等三断言）。

### B 类：模型感知 auto（已落地 2026-10-18，`hcu_adapter/model_env.py`）

| 变量 | 去向 | 理由 |
|---|---|---|
| SGLANG_DSA_FUSE_TOPK=0 | model_env（hf config 含 index_kpool 等 → setdefault） | fused topk 无 HIP 臂 |
| SGLANG_DISABLE_DSA_INDEXER_FUSION=1 | model_env（同上） | rope_first/indexer 融合无 HIP 臂（上游逃生门） |
| SGLANG_MAMBA_CONV_DTYPE=float16 | model_env（fp16 + GDN 键 → setdefault；bf16 显式排除） | 上游 conv 池硬编码 bf16，fp16 首 forward 必崩 |
| HCU_TRITON_CONTIG | **改判不落**（默认已 =1） | hcu_env 默认即目标值 |
| HCU_FA_IMPL / HCU_LINEAR_ATTN_GDN | **改判不落**（默认 auto 已自适应） | 手敲多系 BW200 早期配方 |
| SGLANG_DEEPEP_BF16_DISPATCH | **改判留配方**（工作流层参数） | CLI 等价 --deepep-dispatcher-output-dtype bf16；R-04 fp8 解锁后退役 |

开关 `HCU_MODEL_ENV`（hcu_env 注册，default auto；off 退回手敲）；registry 登记
op=model_env；BACKEND_CATALOG/UI 快照/yaml 三处同 commit。**生效机制（53ebad0
终态）**：sitecustomize 期对 `--model-path`→config.json 递归段扫描做 **argv
嗅探**（首版 importlib 包装 ModelRunner 方案拦不到 launch 路径静态 import，
真实 serving 从不触发——零 env 四门首跑即抓出）；boot 日志实证行
`model-env default ... (model-derived, argv sniff <model-path>)`。规则钉：
`tests/adapter/test_model_env.py` test_apply_model_env（DSA 双设/无关不动/
fp16 GDN 设/bf16 GDN 不设/显式赢）+ test_apply_from_argv（嗅探臂）。

### C 类：留调试（手册在册即可）

`HCU_PREFILL_CP_DEBUG`、`HCU_FA_EMU_DEBUG`、`HCU_FP8_TRACE`；
`HCU_PREFILL_CP=1` 特性 opt-in 保留为配置项。

### 防复发

cookbook §0 已注明 seam 默认清单 + "新配方行内每个 env 必须标注去向"；PM 验收检查单
新增"新增 env 是否回仓"一项。

## 客户部署建议（一句话）

什么都不设。需要调试/隔离时按上表显式设置，并看启动日志的
`HCU adapter env:` 行确认生效来源。

## 给维护者

- 新增变量：`hcu_env.py::REGISTRY` 登记（env/default/auto/about 四项，
  auto 规则写成无副作用的探测函数）→ 本手册加行 → 若是高危算子快关，
  同时走 `kill_switch.py` 注册 + gate 测试。
- 自动规则必须**可离线判定**（arch/wheel 探测，不发网络请求），且失败时
  静默回退默认值（resolve 已兜底）。
- `resolve(name)` 返回 `(value, source)`；行为接线处禁止再裸读
  `os.environ`，统一走注册表，保证日志汇总不漏。

**拍围猎推进（2026-10-22 晨，续 R-08/拍定性）**：
① `HSA_KERNARG_POOL_SIZE=8388608` 实测=**无操作**（nodspark 免 profiler 日志
吞吐 7.33 tok/s/rank 与基线逐位一致）——env 梯子两连败（LARGE_LAUNCH 同），
与"拍=大同步固定成本"定性互证；
② **拍非 dp-attention 专属**：纯 TP8EP8（无 dp 汇聚）同负载 301ms/步
（53.1 tok/s 总）vs dp8 273ms——拍在两拓扑都在，dp8 反而更快（61 次/层 TP
AR 便宜得很）；共享嫌疑面收窄到每步骨架的 lm-head/logits/采样相位
（nods 拍核=Cijk_S_PostGSU lm-head GEMM 55.4ms + 中步 copy 81ms）；
③ **aiter AG 无罪**：nods trace `aiter::allgather_vec` 410 次均值 24µs——
拍不是汇聚核慢，是下游消费核等的数据迟到（拍核=先读汇聚缓冲者）；
④ **nods 流 97.5% busy**（idle 仅 68ms/2738ms）：拍不是空闲等待，是核内
拉伸（真跑但慢 50×），时长逐字复现（80.9/55.4ms）= 确定性机制非热/频抖动；
⑤ **profiler 毒化 TP8**：TP8 拓扑下 profiled 8.3s/步 vs 未 profiled 301ms
（28×，逐核 ~1.5ms 额外失速、507 核 >100ms、含 nccl AR 88ms）——R-08 提交
路径病在 TP8+profiler 组合下全面爆发；dp8 下 profiler 却近似无感（268≈273）。
**TP8 拓扑取证一律免 profiler（日志吞吐法），trace 仅 dp8 可信**；
⑥ profiler teardown 杀服务器第 3 次（TP8，05:52）——跨拓扑 100% 复现，
num_steps 自动停+导出后必崩，系统性问题确认；
⑦ MHC A1 双针（use_fused_stats 放行 HIP + mhc.py _is_hip 硬判）四门全绿
图捕获零错但吞吐中性（7.28 vs 7.33）——**trace 家族总额是拍拉伸转嫁**的
教训入账（真实功量 µs 级）；补丁保留（每层 ~10 核→2 核，图规模 -10%），
diff 存 tmp_fetch/MHC_PATCHES.md 待 needle 化。
下一步：拍机制取证需换工具（DTK rocprof/带内计时器/图内 hipEvent），
trace 族在拍存在时不可用于功量归因。

## DeepInfer 宿主参数

下列参数用于固定版本的 DeepInfer 接入，未配置时不启用模型 plugin。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `HCU_CONFIG` | 空 | 共用部署配置文件路径；此引导变量直接解析环境/default，避免配置发现递归 |
| `HCU_WORKER_CONTEXT` | 空 | 内部继承的 DeepInfer worker 安装参数，由 bootstrap 写入；不建议手写 |
| `HCU_BF16_TFLOPS` | `0` | DeepInfer MFU 标定输入；不改变算子数学 |
| `HCU_LIGHTOP_OPS` | `0` | DeepInfer LightOp 默认路径开关；具体 `ops` 配置仍需匹配实际 provider |
| `HCU_NATIVE_FLASHMLA` | `0` | DeepInfer native FlashMLA 路径开关 |

`HCU_MOE_ALIGN_FUSED`：默认 `2048`，上游已有的 MoE 对齐融合阈值；`0` 关闭，小于等于阈值的 top-k lanes 使用融合实现。此处补齐原有变量的文档登记，不改变默认值。

### Same-count foreign PCI topology guard (2026-11-20)

When the preset XML GPU count matches the visible count, the guard also compares GPU PCI addresses with the host DRM render-device addresses. Known XML GPU addresses absent from the host clear NCCL_TOPO_FILE so RCCL discovers sysfs topology. Unknown addresses remain conservative; the explicit HCU_NCCL_TOPO_GUARD=0 override is preserved. This covers S9 gfx938 with an eight-GPU image preset from a different machine. Regression: tests/adapter/test_nccl_topology_pci.py; combined with existing environment guards, 18 CPU tests passed. Full-model verification is recorded separately.

### GLM-5.3-Flash blockwise FP8 TP8 确定性

HIP 上，SGLang v0.5.22 的 `--enable-deterministic-inference` 或 `rl_on_policy_target` 为此模型应用 `glm53_block_fp8_determinism: fixed`。嵌入式 Engine / Ray 脚本需设 `HCU_ADAPTER_HOST=sglang`。桥接保留 DSA，radix cache 沿用上游和调用方设置。
HIP 上的 `batch_invariant_ops.mean_dim` 多维网格补丁在整个进程生效（不限于 GLM-5.3-Flash），避免 Wave64 在 `M*K >= 2^24` 时触及一维 `2^32` 线程上限。
原生开关默认关闭 TileLang mHC（显式设为 `true` 时保留），默认设 `HCU_FUSED_MOE_IMPL=triton`。显式环境变量优先于 HCU_CONFIG，两者均优先于默认值。额外开启 `HCU_GLM53_LIGHTOP_BLOCK_FP8_MOE=1` 时仍需配 `HCU_FUSED_MOE_IMPL=triton`。目前仅做了 CPU 路径测试，尚未验证真机多卡、图重放、端到端精度和性能。

下列开关默认均为 `0`。部署配置的 `ops` 下设置 `glm53_block_fp8_determinism: fixed` 可一起启用。两节点 gfx938 TP8 复现见 [启动与验收示例](../examples/glm5.3-flash-blockfp8/README.md)。

| 开关 | 启用范围 |
|---|---|
| `HCU_ORDERED_TP8_BF16_REDUCE` | 正常 TP 与 attention TP 的 8 rank BF16 原地归约。配合 `--disable-custom-all-reduce`。 |
| `HCU_KDA_FIXED_SAFE_GATE_ANCHOR` | 下界位于 −5 到 0 的 KDA safe-gate，固定基准行及前缀扫描分块。 |
| `HCU_GLM53_FIXED_KDA_PROJECTION` | GLM-5.3-Flash 未量化 KDA 的 BF16 投影。 |
| `HCU_FIXED_BLOCK_FP8_DENSE` | E4M3、128×128 权重块与 FP32 scale 的 dense GEMM。 |
| `HCU_DSA_ORDERED_SHORT_TOPK` | HIP 下固定 KPool 未量化投影、旋转和 Triton 打分分块。长短上下文均按逻辑位置输出。KPool 分数按 IEEE-754 位序降序比较（+0 优先于 -0），位模式相同时优先较早位置。启用 hcu 插件时让位。 |
| `HCU_GLM53_FIXED_MHC_STATS` | 未融合 GLM mHC 的固定 FP32 混合统计。 |
| `HCU_GLM53_FIXED_EAGLE_PROJECTIONS` | GLM EAGLE 的 EH RMSNorm、BF16 EH 投影和 LM head。 |
| `HCU_GLM53_FIXED_DSA_MATMUL` | 零 RoPE MLA 的固定 BF16 吸收投影，以及固定 IEEE FP32 打分和 value 收缩。 |
| `HCU_GLM53_LIGHTOP_BLOCK_FP8_MOE` | gfx938 TP8/EP1 288/289 专家的 LightOp blockwise FP8 实验档。 |

### SGLang Hook 别名传播

| 变量 | 默认 | 说明 |
|---|---|---|
| `HCU_HOOK_ALIAS_FAST` | `1` | 默认使用已匹配官方函数的 CPython CPU 原生扫描；设 `0` 恢复官方全量扫描。不支持平台、源码漂移或缺少构建条件时保留官方扫描并打一条 WARNING。缓存完整性错误显式报错。 |

配置目录：`hook_alias_propagation: fast|stock`，`fast` 为 production（默认），`stock`
为 validated（回退路径）。支持条件、
回退、缓存及测试边界见 [Hook 启动优化](sglang-startup-hook-aliases.md)。
环境摘要延后自动探测复用上游现有 `resolve(..., evaluate_auto=False)`，
本项不再新增另一套解析器。
