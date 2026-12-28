# MiniMax-M3 BF16：AITER TP8/EP8 文本验收

2026-12-16，单机 8 × gfx938，服务就绪，八个 rank 完成 Graph 捕获，算术探针
`17 × 23` 正常结束并返回 `391`。HumanEval **161/164，Pass@1 98.17%**。

## 适用环境与前置条件

- Adapter 基线 `b9902a695` 加本次 M3 bridge，Plugin `5582233a6`（#591）；
  使用源码覆盖和 gfx938 native，测试前后源码指纹一致。AITER `0.1.8`（`719082`），
  PyTorch `2.13.0`（`a917fe`），DTK 26.10。
- OpenDAS Core `6d95a597b8` **另有本地专家映射策略补丁**，并非未修改的 Core。
  在 `vllm/model_executor/layers/fused_moe/experts/rocm_aiter_moe.py` 的
  `AiterUnquantizedExperts.__init__` 中，`compatibility.prepare()` 后的等价逻辑如下。
  该 Core 改动不在 Adapter PR 中。未提供等价接口的 Core 不在支持范围内。

```python
policy = getattr(compatibility, "consumes_expert_mask", None)
if policy is not None:
    self.consumes_expert_mask = policy(self.moe_config)
```

## 隔离 M3 AITER MoE

部署 EP8 前确认 Core 构建已包含上面的接口，单独安装 Adapter 无法补齐它。
M3 AITER 的纯 TP 和 EP 都需要 Adapter Worker 在分片导出前还原 W13 的 gate/up 顺序，
并在权重更新时校验分片。EP 还需要在加载和更新时校验专家映射。
推荐使用 `--distributed-executor-backend mp` 和默认 Worker。仅支持同步 `uni` 或
`mp` 执行器。Ray、未覆盖这些操作的自定义 Worker 和弹性 EP 会在配置阶段被拒绝。
如需保留这些配置，可改用 `--moe-backend triton`。

静态 EP 按每层实际生效的 linear 或 round_robin 策略、EP rank 和组大小核对专家归属及
本地编号顺序，在加载时保存已校验的编号表副本。原地改写 Core 的推理张量不会直接改变
已捕获的路由。若替换设备编号表或改写带版本计数的编号表，Eager 执行和新的 Graph
捕获会拒绝使用未经校验的映射。重新加载权重或完成目标模型的权重更新后，Adapter 会先
校验所有层，全部通过后再将编号复制到原设备地址。

纯 TP 和 EP 的目标权重更新保护均以已加载的模型为准。只有 EP 需要校验专家映射。
若 `update_config` 改变了 M3 AITER 或 EP
的识别结果，更新前的检查会拒绝写入，恢复原配置后可重试。若更新结束时发现配置
不匹配，所有 rank 都会阻止推理，恢复配置后仍需完整加载模型或重启 Worker。

纯 TP 和 TP8/EP8 的目标和草稿模型权重更新通过 vLLM 现有的 CPU 通信组确认各 rank 的检查结果。
首次从原始 checkpoint 加载和完整重建模型时，转换前按层检查本地专家的 w1、w2、w3。
先按有效 TP 并行度检查投影的完整尺寸和 BF16 类型，只记录实际写入成功的分片。
缺失、重复或尺寸不足时终止加载。sharded_state 和 runai_streamer_sharded 在 Core 复制前
检查专家张量是否与本地参数形状及 BF16 类型一致，非专家参数保留 Core 的加载行为。
dummy 使用独立加载路径，不经过这项逐专家回调校验。M3 AITER 明确拒绝
Tensorizer 加载；该路径会直接恢复交错的 live W13，无法保证 vLLM 0.33
重新建立可执行的 AITER MoE kernel。
按 checkpoint 格式重载或通过 NCCL、IPC 逐层更新目标模型时，每层的每个本地专家
都必须提供完整且唯一的 w1、w2、w3。每个本地 MoE 层还必须加载一次 `gate.weight`，
启用路由偏置时也必须加载一次 `e_score_correction_bias`。同一更新会话内跨批次重复发送、
漏传或形状不匹配都会使更新失败。转换前校验分片和未填充元素数，提交前确认所有专家层
都完成了转换。目标模型或草稿模型在 NCCL 广播期间加载权重失败时，出错的 Worker
会停止写入，继续接收本次 `update_weights` 调用中的剩余张量，再由所有 rank 一起报告失败，避免其他 rank
阻塞在后续广播。后续更新和提交会被拒绝，直到完整加载或重启。直接写入已处理的
内核权重不经过这套 checkpoint 分片校验。
M3 AITER 的 TP 和 EP 均不支持 `sparse_nccl` 稀疏更新。此路径按连续的 gate/up
分区写入，无法直接更新交错的 W13。各 rank 会在连接初始化和开始更新前共同拒绝
该组合，保留原权重。TP 和 EP 也不支持 `nccl_m2n`。该后端按需接收分片，
单个 rank 加载失败可能导致其他 rank 等待后续通信。各 rank 在相同的两处预检中
同时检查配置和实际引擎类型，拒绝不支持的后端。需要更新时请使用完整 checkpoint 重载。

M3 AITER 不支持 vLLM 0.33 原生 Tensorizer 加载或导出。Tensorizer 会直接恢复
交错的 live W13，既不能由 Adapter 校验逐专家加载，也不能保证重建可执行的
AITER MoE kernel。跨布局迁移和运行时导出请使用 `sharded_state`，该格式导出
连续的 gate/up 分区，重载时再转换为运行时布局。
训练端连接初始化也按 rank 汇总错误。连接建立失败后需重新初始化成功或完整加载，
才能发起下一轮传输。正在更新时不能重新初始化连接。
任一 rank 接收失败后，即使 Core 已经清除传输中的标志，仍禁止导出分片和恢复推理。
草稿更新不改动目标专家映射。若任一 rank 不支持草稿更新，写入前即拒绝本次请求。
更新期间禁止推理、分片导出、Tensorizer 导出和单独关闭训练端连接。目标或草稿更新
发生传输错误时，所有 rank 都需要完整加载或重启，由恢复流程统一释放旧连接。
请通过同一执行器向所有 rank 发起更新，并收取所有 rank 的回包。vLLM 0.33 的
普通 MP 执行器按 rank 顺序读取，遇到错误即停止。更新失败时由最后一个 rank
向控制端报告错误，原始异常记录在出错的 Worker 上。若未配置权重传输引擎等前置检查失败，
各 rank 均保留原状态。权重开始变更后，所有 rank 都成功完成并校验通过才恢复
Eager 和 Graph 推理。传输失败后不再接收或提交本轮剩余分片。恢复时请重启全部
Worker，或在支持进程内完整加载的环境中对全部 rank 执行完整加载。释放旧引擎前，
使用 AITER、DP 和 PCP 均为 1 且启用多卡 TP 或 EP 的执行器会先核对所有 rank 的
M3 AITER 和 EP 策略。这也涵盖从其他模型首次完整加载 M3 的情况。
尚未加载过 M3 的其他模型不参与常规权重更新投票。若策略不一致，保留原同步组并继续阻止推理，
待各 rank 配置一致后再完整加载。即使所有 rank 一起退出 M3 AITER EP，同一批 Worker
仍会同步后续加载和更新的结果。重新进入时若有任一 rank 校验失败，所有 rank 都需等待
下一次完整加载成功才能恢复推理。完整加载会释放旧传输引擎，需要重新初始化训练端连接。
重新捕获 Graph 后再恢复服务。正常推理不增加同步操作。

使用 `save_sharded_state` 导出 M3 AITER 的 TP 或 EP 分片时，Adapter 在 CPU 副本中
恢复 W13 的 gate、up 顺序，保留在线参数和 Graph 地址。导出时需要为本 rank 的
W13 副本预留主机内存。重新加载分片时仍由 AITER 执行一次交错转换。
旧版直接导出交错 W13 的分片无法从形状或 dtype 区分，请用原始 checkpoint 重新生成。

需要隔离 MoE 时，在启动前设置 `HCU_DISABLE_OPS=vllm_minimax_m3_aiter`，
将下方命令改为 `--moe-backend triton`，重启控制进程和全部 worker。
禁用后仍显式指定 `aiter` 会在 W13 交错前报错。已装载的权重和已捕获的 Graph
不支持热切换。该开关独立于 `vllm_minimax_m3_sparse_decode` 和其他模型的 EP4 掩码路径。

## 启动命令

```bash
export VLLM_PLUGINS=hcu_adapter
export NCCL_GRAPH_MIXING_SUPPORT=1
export VLLM_KV_CACHE_LAYOUT=HND
export VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=0
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES="$HIP_VISIBLE_DEVICES"

vllm serve /llm-models-2/MiniMax/MiniMax-M3 \
  --trust-remote-code \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --attention-backend FLASH_ATTN \
  --moe-backend aiter \
  --all2all-backend allgather_reducescatter \
  --kv-cache-dtype bfloat16 \
  --block-size 128 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser minimax_m3 \
  --reasoning-parser minimax_m3 \
  --no-async-scheduling \
  --max-model-len 32768 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 64 \
  --host 127.0.0.1 --port 18203 --served-model-name default_model
```

## 精度口径与失败题

HumanEval 全量 164 题，单次采样，batch 8、seed 42、temperature 0、top_p 1、
max_tokens 30000。使用模型默认思考模板，仅评分最终 `message.content`，提取首个
代码块或使用完整正文。EvalScope 1.15.1 `check_correctness`，每题独立离线容器，
执行超时 4 秒。未重采样、未剔除失败题。

| 题号 | 结束原因 | 输出 token | 结果 |
| --- | --- | ---: | --- |
| 93 | stop | 2665 | 单测失败 |
| 132 | length | 30000 | 无最终答案，计为失败 |
| 145 | stop | 15484 | 单测失败 |

164 题均有评分记录。第 132 题导致严格评测队列返回非零，不能视为全绿。
历史 [Core Triton 结果](README.md) 为 163/164，软件组合不同，不能作为同条件对照。
本次不验证多模态、工具调用正确率、长上下文或性能提升。
