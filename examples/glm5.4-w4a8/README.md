# GLM-5.4 Channel W4A8 on HCU

本示例适用于 vLLM 0.33 的 GLM Loop 文本推理。单机八卡可选择 DP8EP8 混合服务（IFB）或分阶段推理。验证环境使用 DTK 26.10、PyTorch 2.13、Transformers 5.20.2 和 8 张 96 GiB HCU。

## 直接启动服务

安装配套的 Adapter 和 Plugin 后，将 `MODEL` 设为本地模型目录的绝对路径。在空闲的 8 张卡上运行以下命令。每次启动由各 rank 读取自己的权重分片，选择 08 专家布局，无需单独运行权重服务。

```bash
vllm serve "$MODEL" --served-model-name glm54 \
  -dp 8 --enable-expert-parallel --api-server-count 1 --load-format glm54_ifb_direct \
  --max-model-len 32K --max-num-seqs 8 --max-num-batched-tokens 256 \
  --gpu-memory-utilization 0.8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47
```

独立 CP8EP8 Prefill 和 DP8EP8 Decode 使用 `--load-format glm54_direct`，其余参数沿用各自的服务命令。直接加载和下方的 IPC 方式二选一。IPC 启动失败时不会切换为直接加载。

直启模式默认给 worker 留出 60 秒清理资源，已有的 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` 设置优先。该设置不改变 `--shutdown-timeout` 的请求排空策略。停服时请等进程退出并确认显存已释放，再启动下一实例。

## 安装和启动

使用已安装匹配版本原生 `sgl-kernel` 的环境。从仓库根目录以 editable 方式安装 Python 适配层。示例沿用镜像内核的构建标记，适用于版本格式为 `0.0.1+dtk2610.torch2130.<时间>.g<提交>` 的配套镜像。

```bash
kernel=$(python3 -c 'from importlib.metadata import version; print(version("sgl-kernel"))')
export DAS_PLATFORM_TAG=dtk2610.torch2130
export DAS_BUILD_STAMP="${kernel#*+dtk2610.torch2130.}"
python3 -m pip install --no-build-isolation --no-deps -e packaging/hcu-adapter
```

在不同终端进入本示例目录，分别导出 `MODEL` 为同一份 GLM-5.4 Channel INT4 W4A8 权重目录的绝对路径。脚本默认使用物理卡 0–7，在启动前检查卡上没有其他任务。

1. 第一个终端运行 `bash preload.sh`。看到 `Weight cache daemon READY` 后保持进程运行。已经有同配置的常驻权重时，先用 `curl -fsS http://127.0.0.1:8053/health` 确认就绪，跳过这一步。
2. 第二个终端运行 `bash serve.sh`。本分支在 vLLM 0.33 中默认注册 GLM Loop。API 监听 `127.0.0.1:8054`，模型名为 `glm54`。
3. 第三个终端运行 `python3 verify.py`。检查流式与非流式、并发隔离、分块预填充和超过 2048 token 的检索。运行 `python3 test_adapter.py` 检查映射、索引复用和模型配置。
4. 改动计算逻辑后，仅重启第二个终端的服务。需要释放八卡时，先退出所有消费者，再退出 preload。

## 缓存约束

- 使用原生 `vllm preload` 和 `ipc_cache`。每个 rank 把完成分片、打包和类型转换的权重注册为 buffer。消费者按名字重建 Python 视图，使用 `zero_copy`，不复制完整权重。KV、DSA 索引页和请求状态由消费者独立分配。IPC 只省去重复加载，启动时仍有 Python 导入、通信初始化和预热开销。
- 默认交给 vLLM 管理每用户私有 IPC 目录。生产者、在线服务与 Graph 必须使用同一用户、同一系统临时目录和同一布局。复用已有自定义目录时，脚本各终端设置相同的 `GLM54_IPC_DIR` 绝对路径，`glm54_ipc` 会读取该变量，要求为本人所有、权限 0700、非符号链接。切换布局前先确认原 preload 已退出。原生加载器校验 GPU 与并行配置，插件另校验布局版本、rank、配置和索引内容、各分片文件名、大小、inode 和修改时间。服务设置 `fallback=false`，Adapter 默认禁止 `ipc_cache`、`glm54_ipc` 消费者和 FP8 Decode 配方从磁盘重读权重。未就绪或不匹配时中止启动。此检查不等于逐文件校验内容。
- 每卡的 `GLM54 published` 与 `GLM54 IPC bound` 日志应具有相同的张量数、字节数和标识。只改 forward 或算子可以复用 preload。更改权重、并行布局、加载或打包规则时，先停止服务和 preload，更新 `hcu_adapter/features/glm54/preload.py` 的布局版本并重新预加载。禁止原地修改共享权重。
- 可将上面各进程的标准输出和错误输出分别保存到日志，在工作区执行 `python3 check_preload.py preload.log serve1.log serve2.log` 核对同一批权重的两次映射。消费者设置 `--gpu-memory-utilization 0.80`，单卡 KV 预算固定为 8 GiB。脚本不自动清理其他进程。

## DP8EP8 在线 Decode

安装配套的 gfx938 Plugin 和 Adapter，确认 08 预加载已就绪。在第二个终端将 `MODEL` 设为预加载使用的模型路径，然后执行

```bash
vllm serve "$MODEL" \
  --served-model-name glm54 \
  --api-server-count 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 148480 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 512 \
  --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.8 \
  --load-format glm54_ipc
```

服务端口为 8000。上述配置自动启用 FP8 KV、MTP3 和前缀缓存。主模型复用常驻权重，预测层从同一检查点读取。可在各 rank 的日志中查找 `GLM54 paged MTP3` 确认优化已启用。

## 基础 serve.sh 的实现与适用范围

- `serve.sh` 使用 `ipc_cache` 绑定 08 预加载。TP8 负责权重分片与词表输出，计算由 PhaseRunner 按阶段组织，每卡持有 33 个专家槽位。旧版 `glm54_dp_ipc` 和 `glm54_pcp_ipc` 启动命令需改为 `glm54_ipc`，由并行参数选择 DP 或 CP。
- 注意力及共享、稠密 MLP 使用逐通道 INT8 权重和逐 token 动态 INT8 激活。路由专家沿用压缩张量的低位优先 INT4 打包格式及 BF16 通道缩放。路由打分在 FP32 执行。
- 26 个前置层、28 个循环层和 24 个尾层共有 78 组物理权重。循环层运行两次，形成 106 个独立 KV 槽。每轮结束后应用对应的门控残差。第二轮对首轮索引选中的历史及本轮最多 128 个位置执行一次联合 softmax。
- 基础脚本使用 eager 执行，按请求隔离 KV、因果窗口和 DSA 索引。超过 2048 token 时按 checkpoint 的 full/shared 模式计算并复用 Top-K。
- 只覆盖文本生成。未接入视觉编码器、MTP、图捕获、前缀复用或百万 token 上下文。没有使用专用的 reasoning/tool parser。原始聊天模板会启动思考，若只生成几个 token，通常只会得到推理片段。
- `probe.sh` 是脱离 HTTP 服务的八卡短文本检查，需单独运行。`test_adapter.py` 检查页布局、注意力、位置旋转、权重索引等。`verify_quant.py` 使用实际权重对照 CPU 算术。这两个 Python 测试均需将 `MODEL` 设为同一份权重目录。

循环和索引逻辑对照 [vLLM 的 GLM Loop 实现](https://github.com/vllm-project/vllm/pull/77252) 与 [Transformers 参考实现](https://github.com/huggingface/transformers/pull/52355)，使用的提交分别为 `435c10a3342b406cb34aee128e2fd6b84c445cd4`、`253bd4a79290501c0b8872347e2ce5a15a237566`。当前适配不要求安装这两个 PR。

## DP8EP8 混合服务（IFB）

安装配套的 0.33 Plugin，保留第一个终端的 08 预加载。使用默认 IPC 目录时，在第二个终端执行以下命令。主模型从 IPC 获取，MTP 仅从同一检查点读取第 78 号预测层，复用主模型的词嵌入和输出头。

```bash
vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 \
  -dp 8 --enable-expert-parallel --api-server-count 1 --load-format glm54_ifb \
  --max-model-len 32K --max-num-seqs 8 --max-num-batched-tokens 256 \
  --gpu-memory-utilization 0.8 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser glm47 --enable-auto-tool-choice --tool-call-parser glm47
```

IFB 默认每卡分配 8 GiB KV 缓存，可用 `--kv-cache-memory-bytes` 覆盖。

每个 DP 调度器将新提示、在途生成和投机验证行一起送入主模型。106 个执行层各执行一次，层内根据请求选择注意力实现，随后共同执行 EP。混批使用分段图，统一解码使用整步图。IFB 暂不支持 DBO 和大于 1 的 `--ubatch-size`。Prefill 的前 128 个位置沿用 W8A8 投影和稠密注意力。后续位置在压缩 KV 上做 BF16 稀疏 FlashMLA。前缀命中不改变分界，短尾段也不会切换为 FP8 Decode。第二轮循环的 28 层只保留 128 个位置的滑窗，按逻辑位置将窗口和第一轮历史送入同一次注意力计算。DSA 索引在 KV 池之外按物理槽独立分配，暂不支持 KV offload 和跨实例 KV 传输。

IFB 主模型按固定的专家来源顺序进行 FP32 累加，避免请求换卡时因归约顺序变化而改变 BF16 舍入。

排查混批时可加 `--cudagraph-metrics`，查看各 rank 的 `GLM54 IFB step` 日志。同一步中 `prompt` 和 `decode` 或 `verify` 同时非零表示实际混批。

默认开启思考。单次请求可以传入 `"chat_template_kwargs":{"enable_thinking":false}`。在空闲服务上运行 `python3 check_ifb.py`，逐卡比较同一贪心补全请求的原始 token ID，并检查同卡插入请求、文本检索、思考字段、工具调用和 MTP 指标。自定义端口可传 `--base http://127.0.0.1:8054`。

## 可选的 CP8 预填充与 DP8 解码

安装配套的 vllm-plugin-das（v0.33.0，含 `hcu_vllm_das.parallel.glm54_parallel`）后，在同一组八卡上复用上述 preload。容器内执行以下命令，启动前确保 8054 没有其他服务。

```bash
bash serve_phase.sh
# 另一个终端
python3 bench_phase.py warm single chunk batch8 long sparse
```

- `serve_phase.sh` 设置 `HCU_ADAPTER_GLM54_PHASE_PARALLEL=1`、`GLM54_SEQS=8` 和 `GLM54_BATCH_TOKENS=1024`。两份脚本使用相同的 `ipc_cache` 和 PhaseRunner。调整批量后运行 `serve.sh` 不能作为独立的 TP8 性能对照。
- 单机单调度器，vLLM 外层 TP8 提供 IPC 分片和词表输出。第一次推理时只聚合非专家的稠密投影，形成每个 rank 的完整 INT8 矩阵。专家权重保留原来的 EP8 分片。相比 TP8，每卡需要额外的常驻显存和首次调用时间。
- 上下文和数据并行分时复用同一组 8 张 gfx938。每个多 token 块按连续位置分给 8 个 rank，各自处理 64 个头。单 token 行（含单 token 提示或分块尾部）按请求分配，每个 rank 至多 1 行。空行参与通信，写 KV、路由和返回结果前剔除填充。混合批次先执行多 token 块，再一起执行单 token 行。没有独立的 PD 服务或 8 个 vLLM DP 调度器。
- 每个 rank 在原有 KV 空间内保存所有位置的 512 维 latent、64 维 RoPE 和索引键。剩余空间暂存最近一次请求的展开 KV。单步续写时核对整个物理页前缀。未命中或超出容量时根据压缩页恢复。禁止跨请求前缀缓存。第二轮只读取所需窗口，与第一轮历史共用一次 SDPA。
- EP8 使用 all-gather、08 静态布局和异步 reduce-scatter，与共享专家计算重叠。N=6144 的投影按 [#760](https://github.com/HYGON-AI/vllm-plugin-das/pull/760) 获取无工作区的 hipBLASLt 方案。无合格方案时使用补齐后的 INT8 乘法。融合 Q/KV-A、gate/up 和 SiLU 乘法量化均保留 W8 与 CT W4 的不同缩放。
- `python3 check_phase.py` 检查顺序、稀疏窗口和缓存切换。另行在可用卡上运行 `python3 check_phase.py --gpu` 校验 GEMM 和 MoE。基准固定贪心解码并强制忽略 EOS，比较语义时只取首次 EOS 之前的 token。TPOT 包含同批其他请求的调度时间。
- 采样时可设置 `GLM54_TRACE_DIR` 为新建的可写绝对目录。各 rank 分别记录首次本地宽度大于 96 的 CP 步和首次 8 行 DP 步。采样可能明显增加耗时。正式测试使用无采样请求。

## FP8 FlashMLA and offline Graph

See [DECODE.md](DECODE.md) for the C16 online profile, HIP build and long-history Fake PD replay. See [PCP_C4.md](PCP_C4.md) for the separate fixed-prefix Prefill qualification.
