# C4 共同准入与 ABI 回归（2026-12-14）

Adapter #337 与 #338 使用相同的 C4 分发源码，避免同名模块互相覆盖：

| 配置 | 接管条件 | 执行路径 |
| --- | --- | --- |
| TP8 / DP1 / EP | gfx936 或 gfx938、PCP1/DCP1、fp8_ds_mla | gfx938 且 Core 支持显式 provider 时使用 LightOp；其他已知 ABI 走私有 TP operator |
| TP1 / DP8 / EP | gfx938、PCP1/DCP1、fp8_ds_mla | 独立 DP operator，保留 reduced workspace 和原生 cache/metadata 所有权 |
| 其他模型、拓扑、缓存或设备 | 不接管 | 原始路由 |

非目标模型与关闭开关在读取 parallel_config 前返回。prepare 继续检查实际 layer
契约；forward 根据该 layer 已准入的路径分发，不在运行中改写架构标志或 Core 函数。
共同编译因子包含两个 C4 文件、ABI 契约文件、LightOp provider 及 Core indexer 源码。

Core `3e7a4fe` 的原始签名不支持显式 provider。此时 TP8 与 gfx936 一样保留
Core decode 和 workspace，仅在私有命名空间限制 Torch prefill 的逐头临时张量。
每块按 32 MiB 的单个 FP32 逐头张量预算计算，最少一行；不限制最终二维输出。
两种拓扑均保留 AITER 快速路径，DP8 的 paged scorer 和 workspace 替换不用于 TP8。

GLM、稀疏 indexer bridge 和 C4 共用严格 ABI 检查，只接受已检查的旧签名，以及
末尾增加 `prefill_logits_provider: str = ""` 的扩展签名；其他参数名、默认值和
位置/关键字约束变化均拒绝。gfx938 TP8 provider 路径仍要求扩展签名，不绕过缺失 Core 能力。

共同检查还覆盖 scorer 的两个已知扩展：prefill 的 keyword-only
`provider_path=""` 和 paged scorer 的 `cache_layout="NORMAL"`。GLM 的私有 prefill
closure 接受空 provider 关键字并保持自己的 scorer；非空 C4 provider 明确拒绝，
避免只让注册检查通过、实际 prefill 调用却 TypeError。

## 验证范围

- CPU：ABI、两种拓扑正反例、非目标简化配置、kill switch、缓存/PCP/DCP 回退。
- 宿主 CPU：两笔分支各自运行 indexer/GLM 契约集，90 passed、4 skipped；
  跳过项为要求显式 Core 路径的 GLM 源码检查，随后单独补跑。
- 宿主 CPU 补跑：显式提供 Core 路径，并启用 offline bridge 测试宿主标记；
  bridge 与 GLM 契约集各 51 passed、无跳过。
- 同一份真实 provider Core 上验证 GLM 注册与 C4 prepare 均接受该 ABI，
  不替换 Core callable；注册调用被隔离，未执行设备数学。
- Core 来源：已有验证快照 `nmz-final-source-811-20261212_125725/sources/core`。
  所有测试使用 scratch PYTHONPATH，未改安装包或现有模型工作目录。
- 最终两分支真实 Git 合并无冲突；合并树 CPU 清单/路由/注册回归 52 passed，
  宿主 C4/ABI/HY4 回归 103 passed、零跳过。统一实际 layer 标记，保留 HY4 原始分支。
- scorer ABI 补齐后，两分支各自完整 C4/ABI/bridge/GLM 宿主合同 142 passed、
  零跳过；包含隔离子进程对真实 Core 的 bridge 注册及健康检查，以及实际 GLM
  scorer closure 的空/非空 provider 调用。设备检测只用于隔离 ABI 注册测试，
  没有设备算子执行或伪称设备验收。
- 最终 scorer 修复后的真实合并树完整合同（增加 HY4、all-to-all registry、CPU
  manifest）178 passed、零跳过；scratch 补齐原仓库 .github 工作流后完整重跑。

这不是新 head 的 HCU 数值、Graph、服务启动或全模型精度验收；合并发布前仍需
使用最终三仓组合执行设备门禁。TP8 gfx938 不能在只有旧 ABI 的 Core 上启动该优化。
