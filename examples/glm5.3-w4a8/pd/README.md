# GLM-5.3 CT W4A8 P/D 配方

使用官方 SGLang 0.5.22（历史节点提交 `baa9befa`）以及 HYGON adapter 和 plugin 的 `release/sglang_v0.5.22`。以下参数来自 DTK26.10 四节点配方。历史组合及其验证范围见 [adapter #67](https://github.com/HYGON-AI/adapter-das/pull/67) 和 [plugin #38](https://github.com/HYGON-AI/sglang-plugin-das/pull/38)。

使用已安装 adapter 和 plugin 的镜像时，按硬件形态分别选用内置 YAML，并使用官方入口 `python3 -m sglang.launch_server` 启动：

- **BW1000（`gfx936` 8×64G）**：`glm53-w4a8-prefill.yaml` 和 `glm53-w4a8-decode.yaml`（脚本默认选用此对配置，用于下述源码环境复现）。
- **超节点 BW1300（`gfx938` 4×144G，MegaMoE `fabric` + MNVL）**：`glm53-w4a8-supernode-prefill.yaml` 和 `glm53-w4a8-supernode-decode.yaml`。
- **标准 8 卡 RDMA 服务器（`gfx938` 8×144G）**：`glm53-w4a8-8gpu-prefill.yaml` 和 `glm53-w4a8-8gpu-decode.yaml`。

指定内置或外部配置文件的方式见 [镜像启动配置](../../../docs/env-vars.md#glm-53-的镜像启动配置)。本目录的脚本用于 BW1000 源码环境复现。

每节点 8 卡。Prefill 使用两节点 PP2/TP8/CP8/EP8 和 DeepEP normal，
在末段运行同一 checkpoint 内的单层 NextN，并关闭 graph。
Decode 使用另两节点 TP16/DP16/EP16、DeepEP low_latency，decode graph
最大批量为 16。两端均使用 EAGLE、top-k 1、5 步和 6 个草稿 token。
Prefill 配方设置 `SGLANG_ENABLE_CP_V2=1`，与原生 GLM 的策略 CP 及每 rank
物理补齐方式一致。旧 CP 的 32-token 请求曾在首层 attention 出口出现部分行全零；
两组 CP v2 短前缀对照恢复，但完整数值精度仍在验证。

先配置宿主代码目录和 checkpoint，再在每个角色的两台节点设置对应的
`NODE_HOST`、`NODE_RANK=0|1`、`DIST_INIT_HOST`。同一角色必须共用
`DIST_INIT_HOST` 和 `DIST_PORT`。以下路径和地址均需替换为实际部署值：

```bash
export ADAPTER_DIR=/path/to/adapter-das
export PLUGIN_DIR=/path/to/sglang-plugin-das
export SGLANG_DIR=/path/to/sglang
export MODEL_PATH=/models/GLM-5.3-CHANNEL-INT4-w4a8-MTP-int4
export NODE_HOST="<this-node-ip>"
export NODE_RANK=0
export DIST_INIT_HOST="<role-node0-ip>"
export PORT=30861 DIST_PORT=30961 BOOTSTRAP_PORT=30969
bash "$ADAPTER_DIR/examples/glm5.3-w4a8/pd/prefill.sh"
```

decode 两节点改用各自的地址、rank，设置 `PORT=30862 DIST_PORT=30962`，
运行 `decode.sh`。模型服务应分别就绪后再启动 P/D router；本目录不自动
申请节点、停止已有服务或修改容器依赖。

脚本保留调用者的 `PYTHONPATH`，可在启动前选择已验证的隔离 FlashMLA 包。
当前节点还需要配套的 SHCA Mooncake/verbs/provider/net plugin；版本、
哈希、原安装备份与验证范围见
[通信记录](https://github.com/HYGON-AI/adapter-das/blob/659d004853bf2489b155355576247e25256df30c/docs/glm5.3-w4a8-network.json) 和
[开发记录](https://github.com/HYGON-AI/adapter-das/blob/659d004853bf2489b155355576247e25256df30c/docs/glm5.3-w4a8-development.md)。
将隔离包目录放入 `PYTHONPATH`、配套动态库目录放入 `LD_LIBRARY_PATH`，
并设置 `IBV_DRIVERS=shca`、`CPATH` 指向匹配的 SDK；保留上游 ABI 检查，
不要同时暴露通用和 SHCA 两个 Mooncake distribution。
当前 SHCA 网络配置可设置 `NCCL_NET="NCCL RDMA Plugin v8"`，
使初始化失败时不回退到 socket 网络。不能将这些节点的依赖布局直接视为其他
SHCA/DTK 环境的通用安装方案。

两种角色均使用 `--quantization compressed-tensors` 和 `deep_gemm` runner，
保留专家 W4、动态 token INT8 激活以及普通 Linear 的 W8A8/ignore 规则。
`HCU_W4A8_MOE=native`、`HCU_SLIMQUANT=0`、
`SGLANG_OPT_USE_TOPK_V2=0` 固定在配方中；不额外指定
`--dsa-topk-backend torch`。Ninja 使用镜像已有 wheel 内的原生二进制，
Triton/Torch 编译缓存默认在各容器本地。

配方通过 plugin 的 `SGLANG_HCU_GLM_CT_BF16_ROUTER=1` 选择原生 BF16
gate 投影，通过 `SGLANG_LIGHTOP_TOPK=1` 选择已有的公共 LightOp 专家路由。
前者只覆盖 GLM DSA compressed-tensors 的 BF16 gate，FP32 权重优先；
后者在可用的静态 bias、归一化分组路由分支生效。二者在 plugin 中默认关闭，
需使用包含对应支持的 plugin 版本。组件对照与完整模型验收分别记账，见
[MoE 对齐记录](https://github.com/HYGON-AI/adapter-das/blob/659d004853bf2489b155355576247e25256df30c/docs/glm5.3-w4a8-moe-alignment.json)。

指定底座及 plugin 已能识别 DeepEP 的 vendor `quant_type` API；配方设置
`HCU_DEEPEP_BRIDGE=0`，关闭面向旧 SGLang 的 `use_fp8` wrapper，
避免其隐藏原生签名并将 W4A8 INT8 误判为 FP8。CT 配置、checkpoint
名称和格式继续保留，合格的 channel W4A8 DeepEP 专家复用底座的
`HCUW4A8Int8DeepEPMoEMethod`，不通过改变模型的量化标签选择路径。

当前 gfx936 节点的连续 W4A8 HIPC 需要 COV5。使用固定 DeepGEMM
提交 `b061ec70272a001fca622ea814d3ee163e24bb05` 的源码，在同一镜像中执行：

```bash
HCU_ADAPTER_HOST=none python3 "$ADAPTER_DIR/tools/build_deepgemm_w4a8_cov5.py" \
    --source "$DEEPGEMM_SOURCE" --output "$COV5_OUTPUT"
export PYTHONPATH="$COV5_OUTPUT${PYTHONPATH:+:$PYTHONPATH}"
```

`DEEPGEMM_SOURCE` 指向上述源码，`COV5_OUTPUT` 必须是源码树外的新目录。
构建器校验实际编译的 vendor 源文件和头文件字节，生成独立模块并原子发布，
不写回原源码或安装包。启动时仅在该模块可导入时接入，锁定镜像 DeepGEMM
完整版本及 Python wrapper 哈希，保留公共函数、校验和缓存别名。仅该 wrapper
的私有默认 mode 变为原 HIPC 1002，显式 mode 1006 拒绝；其他算子及共享
vendor 配置保持原样。启动日志记录实际模块路径，registry 记录
`w4a8_contiguous_gemm`。移除该目录或在新进程设置
`HCU_DISABLE_OPS=w4a8_contiguous_gemm` 可跳过接入；恢复原路径不代表
当前节点的原 COV6 算子已经可用。

同一镜像的 Aiter custom all-reduce 也需使用 COV5：原 COV6 模块在这些
节点上没有写入输出。相同源码的独立 COV5 构建已通过 8-rank 实际 embedding
分片的精确求和及变输入 graph 检查，完整模型精度尚未通过。

```bash
HCU_ADAPTER_HOST=none python3 "$ADAPTER_DIR/tools/build_aiter_car_cov5.py" \
    --output-dir "$AITER_CAR_COV5_OUTPUT"
export AITER_JIT_DIR="$AITER_CAR_COV5_OUTPUT/jit"
```

`AITER_CAR_COV5_OUTPUT` 必须是新目录。构建器锁定镜像 Aiter 的版本、
402 份源码/配置摘要和原二进制，通过其公开 JIT/COV 参数只重建 CAR；
其他模块引用同镜像安装文件。各节点必须使用相同的镜像资产。
仅设置编译选项不会替换已有二进制，启动进程须使用上述 `AITER_JIT_DIR`。
本方案不修改 vendor 或 SGLang 源码，也不增加运行时 wrapper。


配方通过 `HCU_RMS_NORM_IMPL=lightop` 对齐原生 BF16 plain RMSNorm，
通过 `HCU_FUSED_ADD_RMS_IMPL=lightop` 单独选择 residual RMSNorm。
plain 路径的实际输入、输出 buffer 和 Graph 验证范围见
[组件记录](https://github.com/HYGON-AI/adapter-das/blob/659d004853bf2489b155355576247e25256df30c/docs/glm5.3-w4a8-plain-rms-alignment.json)；整模型精度仍须独立复测。

## Mooncake PD 分离下的 Decode DCP

每 Pod 4 卡时，Prefill 使用 `NNODES=4 PP_SIZE=2 TP_SIZE=8 CP_SIZE=8 EP_SIZE=8`。
Decode 的 DCP1 配方按每节点的 TP rank 数选择节点内 VP，可用 `DRAFT_VP_SIZE` 覆盖。
例如 8 个 4 卡 Pod 设置 `NNODES=8 TP_SIZE=32 EP_SIZE=32`，脚本选择 attention DP32、VP4。
W4A8 和 Channel FP8 的 Decode YAML 均默认启用 AITER hidden gather，可用
`SGLANG_HCU_DRAFT_VP_AITER_GATHER=0` 对照 RCCL。

两端均需安装包含 GLM PD DCP 移植的 Plugin。Prefill 仍用 DCP1。Decode
各节点设置 `DCP_SIZE=2`、`4` 或 `8` 后执行本目录的 `decode.sh`。
例如 TP16 配 DCP2 时，脚本选择 attention DP8、draft VP1、AG/RS、
两项 `flashmla_kv` 后端和 FP8 KV，并关闭 fused DSA top-k。已有的
`DP_SIZE` 环境变量须与 `TP_SIZE / DCP_SIZE` 一致。默认 `DCP_SIZE=1`。

CT W4A8 使用脚本默认的两份 YAML。Channel FP8 使用对应 checkpoint，
Prefill 设置 `HCU_CONFIG=builtin:glm53-fp8-prefill.yaml`，Decode 设置
`HCU_CONFIG=builtin:glm53-fp8-decode.yaml`。两个角色均使用 `compressed-tensors`。
脚本的 CP8 Prefill 启用 DSA cache layer split。关闭 layer split 且 Prefill
CP 大于 1 时，两端须设置 `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1`。
该组合的实机 Mooncake 传输、换输入 Graph 重放和真实请求精度待验证。

## gfx938 纯 LightOp 配方（超节点与标准 8 卡服务器）

在 `gfx938`（144G）平台上运行官方 SGLang `0.5.22` + `release/sglang_v0.5.22` adapter/plugin 时，推荐使用纯 LightOp W4A8 配方（`--quantization compressed-tensors`，禁用 `hcu_ops`，P/D 两侧均走 FP8 Index-K，不设 `SGLANG_DSA_HCU_INT8_INDEX_K_CACHE=1`）：

1. **超节点（BW1300 `gfx938` 4×144G）**
   - Prefill（`builtin:glm53-w4a8-supernode-prefill.yaml`，2×4 卡 1P8）：`--moe-a2a-backend megamoe`、`MEGAMOE_DCU_PEER_MEMORY=fabric`、`SGLANG_ENABLE_CP_V2=1`、`SGLANG_HCU_USE_LIGHTOP_ROPE=1`、`SGLANG_HCU_GLM_CT_BF16_ROUTER=1`。
   - Decode（`builtin:glm53-w4a8-supernode-decode.yaml`，4×4 卡 1D16，`--speculative-draft-lm-head-vp-size 4`）：`ROCSHMEM_IPC_MNVL=1`（`ROCSHMEM_IPC_MNVL_NPES=32`）、`ROCSHMEM_BACKEND=gda`（`shca`）、`DEEPEP_ENABLE_LL_LAYERED_OPT=0`、`LIGHTOP_GFX938_DECODE_OPT=1` 与纯 LightOp MLA/Norm/SiLU 融合。

2. **标准 8 卡 RDMA 服务器（`gfx938` 8×144G）**
   - Prefill（`builtin:glm53-w4a8-8gpu-prefill.yaml`，单机 8 卡 1P8）：`--nnodes 1 --tp-size 8 --ep-size 8 --attn-cp-size 8 --moe-a2a-backend megamoe`，单机 MegaMoE 改用 `MEGAMOE_DCU_PEER_MEMORY=ipc`（不走 `fabric`），其余 LightOp 与 CP/尾块优化与超节点一致。
   - Decode（`builtin:glm53-w4a8-8gpu-decode.yaml`，1D8 单机或 2×8 卡 1D16）：保持 `ROCSHMEM_IPC_MNVL=0`、`ROCSHMEM_BACKEND=gda`、`DEEPEP_ENABLE_LL_LAYERED_OPT=1`（`group_size > 8` 时启用；单机 8 卡安全无操作）与 `LIGHTOP_GFX938_DECODE_OPT=1`。配方未固定 `ROCSHMEM_GDA_PROVIDER`，使用 SHCA 网卡的 8 卡机请在部署环境显式传入 `ROCSHMEM_GDA_PROVIDER=shca`。
   - **BLAS 调优与网卡/GID**：按实际机器传入 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`NCCL_IB_HCA`、`MC_GID_INDEX`、`ROCSHMEM_IB_GID_INDEX` 及 `HIPBLASLT_TENSILE_LIBPATH` / `HIPBLASLT_TUNING_OVERRIDE_FILE` / `ROCBLAS_TENSILE_LIBPATH` 等站点参数。
