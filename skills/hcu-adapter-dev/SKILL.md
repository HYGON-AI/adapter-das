---
name: hcu-adapter-dev
description: hcu-sglang-adapter 仓库开发规约：算子垫片/影子库新增、三档实现策略、自动化测试要求、高危算子快关与精度定位流程、sglang cookbook (NVIDIA 参数) 直接支持的降级矩阵。改这个仓库的任何代码前先读本 skill。
---

# hcu-sglang-adapter 开发规约

## 海光 HCU 升级到 vLLM 0.36

双机 Mooncake 在隔离窗口内先用随机回执核对代理和独立缓存的直连结果。
对总是先思考的模型，用 `tools/vllm_mooncake_probe.py --max-tokens 2048`
同时给两条路径留出生成空间。只返回思考文本仍判失败。长上下文再用相同和
不同的 cache_salt 对照，分别报告本地命中、外部 KV token 与发送字节。
例如 gfx936 的 Qwen3.6 MTP3 对 8,033 token 的输入可复用 7 个 1,088 token
页，仍传输 416 token。混合注意力的发送字节降幅不能由 token 数直接推算。
固定每题传输数只适用于无缓存命中且分片组数稳定的独立评测窗口。

工具调用分开验收冷缓存、复用前缀、auto、required 和具名选择。探针用
`--host` 直连 P，用每条请求独立的 `--cache-salt` 排除缓存命中。
先按模型的采样设置运行，再保留贪心对照。MiniMax M2.5 用
`--temperature 1 --top-p 0.95 --top-k 40`。即使参数正确，正文出现 JSON
也不能代替结构化 tool_calls。记录调用是否成功，不保存模型思考文本。

模型 L2 遇到强制思考的模板，先检查模型模板与前端日志。用清单的
`reasoning_parser` 选择官方解析器，在 Python 和 Rust 核对独立的思考字段，
只对最终答案做严格判定。GLM-5.3-Flash 使用 `glm47`。不要用字符串截断、
包含正确数字或禁用思考来绕过 G3。保留原始失败状态，报告不保存思考文本。
GLM-5.3-Flash 的 Python 对照仅测文本，按上游要求将图片和视频上限设为零。
Rust 不加该限制。两端文本通过不能推断多模态请求已通过。

按提交号展开 GitHub Actions 的任务列表。草稿阶段仅运行分流时，要单列跳过项。
提交评审后确认结构和 CPU 测试、分词器契约和质量检查均实际执行。CPU 测试机
可能没有 vLLM。进程清理测试只模拟入口和进程载荷，保留真实进程组与信号。
Worker 隔离测试要保留类定义时执行的装饰器及上游接口。新增服务路由告警按
服务去重，随改动运行 test_startup_log_levels.py。

HumanEval 优先用 EvalScope，按模型官方配置开启思考、推理解析器和工具解析器。
分别验收 auto、required、named。按 vLLM 0.36 的 resolve_finish_reason，
强制指定单个函数时检查 stop，另外两种成功调用检查 tool_calls。任何模式都
要求函数名、参数和类型正确。强制调用成功不能证明自动选工具成功。
若原生模板的工具格式与解析器不符，先对照固定版本的官方模板。单函数场景用
`--no-parallel-tool-calls` 请求 `parallel_tool_calls=false`，独立验证 auto、named、
required，并保留未设置该字段的对照结果。单函数通过不代表并行工具调用通过。
核对 `empty_answers` 和 `truncated` 两个独立集合，两者可以重叠。
即使返回 stop 或达到分数阈值，缺失最终文本也必须阻断。按同一模型、同一采样参数
分别测试 DCP+EP、TP+EP+MTP3 和 DCP+EP+MTP3，不能用对照组代替组合的精度。
对 DCP+EP+MTP 出现的空答案，保留默认图模式和默认调度结果，再单独加
`--no-async-scheduling` 重跑相同的 32 题。记录逐题差异和实际草稿接受数，
用另一随机种子复核。不改变其他拓扑的调度默认值，不能把同步对照标成异步通过。
在 0.36 的 TRITON_MLA 上，异步 MTP 验证不能把包含被拒草稿的 CPU 长度上界
当作实际历史长度。先用设备端真实长度计算每个验证 token 能看见的 KV，再按
DCP 分片。覆盖不同查询宽度、空分片、混合预填充、图回放以及总控关闭的对照。
分别核对实际分派、空答案、截断和草稿接受量。单算子图回放不能代替整模 FULL。
检查工具调用的函数名、参数和结束原因。按模型原始对话模板测评，保留思考 token
及被截断的题号。单独的无思考探针不能替代正式精度。使用独立目录保存每次运行，
容器隔离执行生成的代码，核对 0–31 题、pass@1 与完整输出。对 1.16.0 报告执行
`python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-thinking`。
对模板已经写入思考起始标记的模型，例如 Step-5，独立执行
`--require-reasoning-content`，逐题检查结构化思考段。保留原始 token 数，若为零，
报告内容验收和计量失败两种结果。两个参数同时传入时两项都必须通过。
可加 `--expected-generation '{"temperature":0.6,"seed":0}'` 检查真实任务采样配置，
按模型修改参数。只核对 generation_config 内的种子。截断时检查 repeated_tail，
它标记末尾 2048 个字符内周期不超过 32 的连续重复，不记录推理内容。
逐轮保留原始结果，改变随机种子或思考强度后重测整组，不合并不同轮次的正确题。
另外用 `python -m tools.vllm_tool_probe "$PORT" "$MODEL"` 检查结构化工具请求。
直接给出订单号时，可能立即调用工具。分别记录 structured_ok、has_reasoning 和
tool_ok。可另加 `--compute-order`，要求先算出同一个订单号再调用，保留两组结果。
双节点分别检查直连 D 端和经过 P、D 代理的结果。采集完工具请求后再取指标基线。
非思考模型给探针加 `--without-thinking`，报告检查时去掉 `--require-thinking`。
正确率门槛使用事先确定的基线，
截断或未执行必须调查后复测。双节点使用 P 端 PCP8+EP8 HT 和 D 端 DP8+EP8 LL，
区分 Hy4-preview 的 MTP3 与正式 Hy4 的 DFly5，记录真实服务端的 KV 与 RDMA 计数。

双节点 EvalScope 在工具和独立对照请求完成后采集 P、D 各自的 /metrics，评测结束后
再次采集。独占、每题一次 P 端传输时，在报告校验中传入
`--mooncake-metrics P.before P.after D.before D.after --draft-width 3`。
正式版 DFly5 用 5。未启用草稿时省略 --draft-width。命令核对传输次数、外部 KV、
失败、过期与提议宽度。按拓扑和连接器协议预先确定每题提交数。例如已验证的
TP2+EP 对称双机 MooncakeConnector 每个生产 rank 提交一次，使用
`--transfers-per-task 2`，32 题必须有 64 次成功提交。默认仍要求总计 32 次。
不要从最终观测倒推参数。不要把这个倍数套用到分层传输或缓存命中场景。
仅凭聚合计数无法证明每个请求的对应关系，保留两端超时和客户端重试日志。
其他拓扑不得套用单生产端计数。通过 expected-generation 检查 timeout、retries。

保留原始 Prometheus 标签。先按 `model_name` 与 `engine` 比较两次快照，再聚合。
任一引擎缺失、重启导致计数倒退或发生新增错误均判失败。空闲引擎的草稿增量可为零。
V4.1 Flash 的 PCP8 → DP8 分层传输已观测到 P 暴露 1 个引擎、D 暴露 8 个。
这个拓扑的 DSpark5 验收使用 `--draft-width 5 --transfers-per-task 8 --expected-decode-engines 8`。
若两次快照都只采集到部分 DP 引擎，即使传输总数正常也不能通过。
引擎数和每题发送数独立核对，逐 rank 归属还需对齐两端传输 ID 和分层日志。

GLM-5.4 用 glm47 解析推理和工具，先检查权重中的模板是否默认 max 且保留历史思考。
Step-5 使用 step5 解析两者，检查生成提示是否带思考起始标记。两者的工具探针和
EvalScope 编程评测按官方采样核对 temperature 1、top_p 0.95。Step-5 用 top_k 0。
记录实际送给服务端的请求。不能将旧版本无工具的精度直接视作新模板通过。

Step-5 先核对模型仓库版本、分片索引和 SHA-256。W4A8/W8A8 混合权重须区分
路由专家、主干线性层、输出头及保留 BF16 的层。不得根据模型名推断所有层的格式。
v0.36.0 的 L1.5 先在实际测试环境导入 `tblib.pickling_support`。收集阶段缺依赖时
检查 `inventory.log`，在同一个隔离环境执行 `python -m pip install --no-deps tblib`
后重跑原清单。按 `summary.json` 和 JUnit 核对每组结果，不能仅检查进程退出码。

单卡 L1.5 的 step5-csa 组固定 57 项上游测试。BF16 和 E4M3FN 的内核结果不代表
E4M3FNUZ 可用，也不代表整模型支持。gfx936 上这些 FP8 数据仅用于算子合成测试，
模型权重用 BF16 或整数，KV 按各后端实际支持范围选择。

GLM Loop 和 C4 的稀疏索引必须按实际 Core 接口检查默认参数、块布局和并行范围。
v0.36 的直接 Triton 入口只读块平铺布局，SHUFFLE 多 token 解码走可识别布局的
上游调度入口。禁止伪造架构或全局打开 AITER 代替硬件检查。用真实主模型、MTP
和输入变化后的重放分别验证。大权重先核算打包和展开的显存差异，逐卡记录权重、
通信、KV 和图模式。加载完成、成功服务、精度通过分别记录。

PD 分离和 KV 卸载的首选 CI 为 `vllm-mooncake`。用配套 wheel 及固定版本的
上游代理，在两卡上分别跑 MooncakeConnector 和 MooncakeStoreConnector。
双节点上卡前，在各自实际推理容器中运行
`python -m tools.vllm_pd_checkpoint scan "$MODEL"`，在模型目录外分别保存为
`p.json` 和 `d.json`。收集到同一目录后运行
`python -m tools.vllm_pd_checkpoint compare p.json d.json`。默认只比较配置、分词器、
索引和分片结构。不同来源的权重需要在两端扫描时加 `--full` 做完整字节复核，
或比较已验证的逐分片 SHA-256 清单。不能用目录名、权重总量或 header 证明内容一致。
共享盘迟挂载时，宿主机和容器可能看到不同目录。先核实容器内实际文件和卡的使用者，
启动期间有其他任务抢先占卡时撤下自己冲突的一端，待可用再启动。

gfx936 上复测 v0.36 的 mHC 时先不传 `HCU_VLLM_MHC_IMPL`。检查实际构造的
`MHCPreDelayedOp` 的 HIP 分发，覆盖首层广播、后续层传递的 pre_mix、残差和
归一化。即使已注册 Pre、Post 与 Head，延迟入口仍可能进入 TileLang 并在
预热时触发 ThreadSync 错误。Torch 模式复用 Core 的 `forward_native`。
显式选择 AITER 的结果与默认路径分开记录。验证源码时先核对模块的实际路径，
避免 sitecustomize 提前加载旧 wheel。

V4.1 的 FP8 参考索引器需要将主机元数据操作留在图外。优先读 Core 已解析的
`compilation_config.use_breakable_cudagraph`，仅未解析时回退到旧版接口。
不通过环境变量强制开启。用 `python -m pytest -q tests/adapter/test_dsv41_indexer_graph.py`
覆盖显式关闭、自动开启和拒绝 FULL 的边界。实际启动检查捕获模式及重放计数，
区分权重量化、索引器精度与 KV dtype。
gfx936 上只在使用 FP8 参考实现、PCP 与 DCP 均为 1 且上游默认混合图时选择
PIECEWISE。显式图模式、MXFP4、其他架构和关闭总控的请求保留原配置。
用 `python -m pytest -q tests/adapter/test_hy4_platform_config_hooks.py` 复核边界。
实际评测启用 `--cudagraph-metrics`。预热完成后复制服务日志，在独立请求窗口结束、
统计表刷新后复制同一份日志。给 `python -m tools.vllm_evalscope` 追加
`--graph-logs decode.before decode.after --expected-graph-mode PIECEWISE`，
仅计算新增统计。按预先声明的模式验收，不依照实际降级临时改变预期。
普通 L2 的混合图检查仍要求 FULL 和 PIECEWISE 都有调度。草稿接受率独立计量。

PD 必须核对答案、外部 KV 和传输字节。Store 通过独立写入、回读进程排除本地命中，
检查 save_put、load_get、失败数和相同随机前缀的答案。CPU 内存和磁盘卸载分开报告。
单机双卡通过后再验证双节点 RDMA、MTP 和 HumanEval。检查环境中只存在与网卡匹配的
Mooncake 发行包，避免重复的 dist-info。新环境变量只用于上游配置不能表达的功能，
接入总控开关。参考官方 recipe 及 cookbook 时核对实际量化、拓扑和默认值。

每次升级固定官方提交和配套 wheel，先跑源码契约、安装态单测、上游 L1.5、
单节点 L2，再按空闲资源并行补齐图模式、精度和跨机用例。旧版报告保留原路径。
Adapter 只负责公共后端、算子和上游接口差异，模型注册和配置归 Plugin。
上游具备同等能力时优先用原实现。每个适配点要有停用条件、总开关关闭测试、
回退测试和实际命中证据，新增平台命名使用 HCU。升级索引器时分别验证预填充、
解码的 logits_dtype、TopK 行区间、ShardQ 打包顺序和多块输入。
PD 验收先确认 P、D 健康，再核对代理返回、独立请求、外部 KV 命中、
RDMA 传输计数和实际 MTP 宽度。单独标记已启动、传输通过、精度通过及阻塞项。

多机验证以全部已授权且空闲的 HCU 为并行预算。每轮先在宿主机核对计算进程、物理卡号、显存和利用率，
再对照容器可见设备及当前作业分配。八卡独占且空闲的节点同时分配八卡，设备单测与模型回归分开占卡。
对共享节点仅用已授权的子集，只有明确允许且确认整机无人使用时才能扩至八卡。
按卡型、显存和拓扑排单卡、TP、PP、EP 和复合任务，避免重叠或为占卡重复跑同一组。
记录卡号、进程、端口、提交和证据。结束后立即回收本轮服务，为下一项分配空出的卡。
推理命令沿用官方选项，设备掩码属于调度环境。共享文件系统、CPU、内存出现瓶颈时错开加载和编译。

稠密 GEMM 先用无额外参数的官方路径做对照。显式切换使用 `--linear-backend boltops`，
也接受 `--gemm-backend boltops`。检查真正执行的算子、图内目标和默认路径的隔离。
范围是原生未量化线性层。MoE、量化层和输出头按实际调度分别验证。
`VLLM_HCU_USE_CUSTOM_OPS=0` 时显式请求必须报冲突。强制后端不能悄悄回退。
扩展 KV 同时验证扩容和首次生成，单独记录默认设置以及显式分配器设置的结果。
AITER EP 新尺寸必须覆盖每个 rank 的掩码、无命中输出、图回放和真实模型精度。

L1 设备测试单独运行 `python -m pytest -p tools.vllm_lane -q tests/kernels/test_vllm_boltops_gemm.py`。
记录已安装 BoltOps 的版本和计算架构。验证 BF16、批量 BF16、FP32、逐通道和分块 INT8、AWQ，
仅在 gfx938 补测 E4M3 权重。使用非均匀缩放和 AWQ 零点，对比 FP32 参考和两次换输入图回放。
区分 A16W4 的 AWQ int32 打包与原生 FP4。只有导入成功、MoE 通过或存在配置目录，都不能证明 GEMM 精度。
不要因单算子通过而替换模型默认后端。新增设备文件后运行 `python -m tools.cpu_contracts check`，
核对测试选取和实际执行数，防止 CPU 用例因文件名前缀而被跳过。


先核对官方提交 `770a0d5eab903ce8c34f7fd24334cb190dabae94`、已装 wheel 及两个扩展的来源。
L1 用独立进程执行 `ci/vllm_host_lane.sh`。L1.5 绑定官方源码、测试文件摘要和完整 node ID，
先收集再执行，逐项查看 `summary.json`，observe 进程退出成功不能替代数值验收。
L2 保留原有四道门，另记实际执行后端、题集、并行配置和显卡。
并行回归使用 tests/manifests/vllm_hcu_v036.json。先单卡 TRITON_MLA，再以相同模型测 PCP2 或 TP2+DCP2 加 EP、MTP3，逐项核对实际 rank、草稿接受量和精度。
Core 的注意力类缓存可能跨引擎配置复用。缓存键未包含的异步调度、图模式、MTP 和总开关由每个 builder 核对。用两个已分配的 HCU 运行 `HCU_GPU_IDS=0,1 OUTPUT_DIR=results/comm bash ci/vllm_extended.sh vllm-comm`。总开关打开时，两端须各提交 8 个 TRITON_MLA 校验值，覆盖拒绝 0 至 3 个草稿、混合长度、跨页和空分片。改变未来 KV 后，较早行必须保持不变。数值回归和整模 HumanEval 分开验收。
扩容时不能设置固定 KV 字节数。NUMA 绑定核对实际进程。preload 开启后禁止磁盘回退，重启消费端复核张量映射。单卡和双卡的 L1.5 清单分开执行，分配的设备数须与清单一致。

### vLLM serve 参数与 CUDA Graph 验收

日常服务从 `vllm serve /models/Qwen3-8B` 开始。四卡用 `vllm serve /models/Qwen3-8B -tp 4`。自动适配上下文只加 `--max-model-len -1`。服务端通过已安装包的入口自动发现，不设置 `HCU_ADAPTER_HOST` 或 `VLLM_PLUGINS`，也不要求用户先运行 unset。检查实际选中的平台、注册的扩展和执行后端。若自动发现失败，修复打包或注册。隔离单测使用的变量不得泄漏到服务命令。文档先给最短启动命令，CI 复现参数和历史故障命令另列。

优先 BF16 计算。模型和引擎默认已选 BF16 时省略 --dtype。运行时检查引擎配置的 dtype 和 kv_cache_dtype 两个独立字段。gfx92a、gfx938、gfx946 用 fp8_e4m3，gfx928、gfx936 用 fp8_e5m2，支持打包缓存的 MLA 模型另测 fp8_ds_mla。AWQ 权重和 INT8 MoE 均需单独确认实际计算精度，保留已有 FP16 回归。动态 W8A8 参考官方 TritonExperts 的 INT8 分支，核对两次 GEMM 的 BF16 舍入和模型输出精度。

PP2 + MTP3 单独运行，保持默认图模式。核对两阶段 worker、SpeculativeConfig、/metrics 中的草稿数、接受数与三个位置的计数。分别记录 PCP2 + EP + MTP3 和 DCP2 + EP + MTP3。禁止用纯 PP 的结果替代复合策略。启动后的短回答不能替代 32 题并发回归。

验证时记录当前 Python 与 vllm 入口所在环境、安装的两仓版本和实际命中路径，禁止从 PATH 借用另一版本的 CLI。默认启动先做真实请求，再单独测有显存上限的边界条件。从新终端复验，既查 CLI 位置也查包导入来源，防止镜像的 PYTHONPATH 遮蔽本地 wheel。并发测试隔离各自的打包目录。

v0.36 的 Qwen4 QSA 从官方 qsa_indexer 取得元数据和缓存，沿用 get_kv_cache_config 的 manager_config，仅替换必要的 spec。图调度分别验按解码宽度和按 token 数索引的路径。HCU FP8 KV 匹配复用 Adapter 的 FP8_KV_DTYPE。架构匹配后还要检查本地算子可用性。配置测试、设备测试、模型精度分开记录。

AITER 普通 AllReduce 由总控和算子开关共同控制。选用时默认分发上限为 8 MiB，显式配置优先。不要改写全局环境、融合算子或 IPC 缓冲区大小。双卡分别跑 Adapter 仓的以下两条专项命令，核对阈值两侧、通信结果和改变输入后的图重放。记录延时和拓扑，不能由一组测量推断所有卡型的最优值。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe
HCU_AITER_AR=1 python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe --adapter
```

Adapter 探针和 Worker 一样先调用 vLLM 的 `load_general_plugins()`，再读取已生效的 AR 策略。单独调用算子安装函数可能在 mHC 注册前失败。原生和 Adapter 各用新进程，分别记录 8 MiB 两侧的选路与双 rank 图重放。

1. 先看目标版本 `vllm serve --help` 和已安装代码。使用官方 CLI、官方键名及默认值。只为模型契约、设备分配、复现或验证目标加参数，并在 MR 标明原因。TP=1 省略 TP。TP=4 在已分配的前四张卡上用 `-tp 4`，不再附加可见卡变量。仅共享节点指定非默认卡、隔离测试或调度器要求时显式限制设备。CI 的回环地址、端口、模型名、上下文和并发上限只用于测试。
2. 不默认添加 `--trust-remote-code`、`--dtype`、`--enable-prefix-caching`、`--compilation-config`、`--enforce-eager` 或固定 KV 预算。扩容测试禁止固定 KV 容量。专项验证才显式选择后端、KV 类型和并行策略。已有参数能表达的意图不再加私有变量。自定义优化必须尊重 `VLLM_HCU_USE_CUSTOM_OPS` 与单算子禁用设置。
3. 每个主要模型族先走默认图模式，再用相同权重、输入、预算、并行度做 eager 对照。Adapter 仓库运行 `python -m tools.vllm_model_suite --compare-graphs --manifest tests/manifests/vllm_frontends_v036.json --model-root /llm-models-2 --out results/graphs`。默认进程仅加官方 `--cudagraph-metrics` 采集证据。短预填充、解码、变更输入和长请求都要测。核对捕获完成、实际运行模式、FULL/PIECEWISE 调度计数和输出。降级、仅完成捕获、超时或缺少指标均须单列，不得计为双模式通过。统计反映调度次数，不能当作底层 HIP 图 launch 次数。
4. MR 分开列出实际运行命令、硬件、两仓提交、对应结果与限制。HumanEval 32 题保留题号级记录，分数变化必须回查。算子图重放、模型图调度、端到端精度是三种独立证据。
5. `--max-model-len -1` 和 `auto` 由官方做容量适配。普通启动可省略长度。专项验证分别覆盖完整上下文可容纳、受限 KV 池缩短、可扩展 KV 预热后二次计算。核对引擎决策、`/v1/models` 的最终正整数和长请求。用 Adapter 的 `python -m tools.vllm_model_suite --manifest tests/manifests/vllm_autofit_v036.json --model-root /models --out results/autofit`，只在缩短用例中单独施加 2 GiB KV 上限。

6. 运行 L2 前同时核对 CLI 路径、脚本实际使用的 Python 和 wheel 来源。复制虚拟环境会留下旧解释器路径。将不匹配的结果单独记录并重跑。
7. 默认并发下验证温度采样。用 `verify_sampling` 覆盖 8、7、6、1、8 条提示，
保留默认调度器、原生 top-k/top-p 和真实图模式。用服务日志核实实际宽度。
在 DTK 26.10 的 gfx936、gfx938 上核对可扩展 KV 的分配器选择，保留用户
对 `expandable_segments` 的显式设置。手动压到四路并发的结果只能用于定位。

### 复核 L1 和 L1.5

- L1 安装 Adapter 后先检查 entry point，发现探针与带 Plugin 的服务环境隔离。慢速节点可以设置 `HCU_L1_TIMEOUT_SCALE=3`，记录超时值。逐文件核对 `VLLM-RESULT`，缺任何文件都不能判定整轮通过。
- 在 gfx938 校验专家重放，先检查真实 ROCm 平台、Adapter DeepGEMM 桥和实际重放结果。不要伪造 NVIDIA capability，官方的 CUDA 工具链探针不能证明 HCU 后端可用。
- L1.5 分别审查单卡、双卡报告中的 cases 和 results。0.36 当前单卡清单含 Step-5 CSA，共 22 组 233 次执行，双卡 preload 另有 3 条。单卡离线测试同时依赖 Qwen3.5-0.8B 和 opt-125m，双卡只依赖后者。分盘时按优先级重复传入 --model-root。核对 summary.json 中 local_models 的目录和来源序号，保留首轮失败和完整复跑结果。更新清单后重新统计，保留默认和强制回退两条路径。
- 发布前分别记录构建用的 Git 提交、两仓 wheel、安装后的包位置、目标架构和真机结果。五个编译目标不等于五种卡都已实测。

### 新版本的 CI 顺序

L2 的 `--compare-frontends` 依次验证 Python 和 Rust，要求输出原始选择日志、Rust 启动证据和逐例输入长度。使用 `tests/manifests/vllm_frontends_v036.json` 复现。
CI 中把仅安装 Adapter 的插件发现探针和已安装 Plugin 的集成测试放在两个独立环境。探针应保留对额外 entry point 的拒绝检查。

1. 先保留基线清单和失败节点。对新 tag 重新收集 pytest node ID，核对改动后的断言和调用链，再更新源码哈希。禁止只换版本号或根据出错数量删除用例。
2. 单卡用 `vllm_l15_v036.json`。离线的 `--model-root` 下放 `Qwen/Qwen3.5-0.8B`，含索引引用的权重分片。独立双卡用 `vllm_l15_preload_tp2_v036.json` 和 `facebook/opt-125m`，检查启动失败、运行中退出及兄弟进程无响应。参见 `docs/frameworks/vllm-ci-gates.md`。
3. 可在不同设备和独立虚拟环境并行跑模型与单测。保留 wheel 哈希、源码提交、硬件、环境、每一层的结果和失败命令。单项修复后先重跑同一节点，再跑完整层。跳过、收集失败、未执行和成功分开汇报。
4. 使用实际日志核对扩容块数、NUMA 绑定、AWQ 内核和 Rust 子进程。gfx938 的 Qwen3-8B E4M3 在利用率 0.85 下短请求成功后并发 OOM，0.55 单独通过。两档都要回归，不能用低占用结果覆盖高占用失败。
5. 0.36 以 `hash_config` 和 `compile_factors` 测哈希。休眠通过 Core 的 `discardable_allocations` 判断整个分配可否丢弃，混合存活分配必须保留。保留 Adapter 与 Plugin 各自一条 MR，并持续更新命令。

通过官方 preload 检查同一个 daemon 和两次独立服务进程，使用 ipc_cache，关闭 fallback，
核对两次映射数量和输出。卡号重映射后只把物理序号传给 SMI 一次。Rust 前端和 Python
前端要使用同一模型、同一题序与生成参数，分别记录通过率和逐题差异。模型生成的程序只在隔离环境判分。
L1 新增 cases/vllm_local_mla_device.py 与 cases/vllm_grouped_fp8_device.py。后者需要启用
HCU_DEEPGEMM_BRIDGE、HCU_TRITON_MASKED_FP8、HCU_TRITON_CONTIG。gfx936 的 DTK
pair32 虽可导入，却拒绝 channel FP8，验证时应区别 Triton 数值回退与原生吞吐。

0.36 把 linear.scaled_mm 拆到 linear.fp8 和 linear.int8。优先使用官方导出的 kernel，
在原生实现不可用时才追加官方 Triton FP8。可选 LightOp 同时核对两个调用方的函数身份。
MiniMax 的 26 参数 Python 包装与 native schema 匹配时保留官方调用，不能复用 25 参数垫片。

## vLLM 0.33 K100_AI 回退

复用 `export VLLM_HCU_USE_CUSTOM_OPS=0`，具体范围见 `docs/env-vars.md`。
有官方替代的可选桥在加载 vendor 或重绑前检查 `hcu_env.vllm_custom_ops_allowed()`，
不使用通用 `enabled()` 解析此跨仓布尔值。保留单算子快关、必要兼容层、
显式 MoE、稀疏 MLA 与 E5M2 缓存契约，不改变硬件检测。测试必须包含总控关且
子项强开、未设置与非法值；整机验收分进程运行默认与关闭两组，不用 CPU 结果代替。

DeepSeek-R1-Distill-Llama-70B W8A8 的干净 Core 迁移先读
[checkpoint 镜像别名](references/deepseek-llama70b-tokenizer-aliases.md)。
优先扩展已有上游 checkpoint 选位，不全局替换 HF tokenizer 类，不改权重元数据。

该模型的 gfx938 dense INT8 特性见
[选择性迁移及 Graph/handle 边界](references/deepseek-llama70b-int8.md)。
只带入已核对的 provider/调用链和回归。更新现有 PR 的主线基线时，保留上游
已合入的 provider、生命周期和测试，不以旧模型验证结果替代合并后的运行时验收。

DeepSeek V4 C4 的 TP8/DP1 与 TP1/DP8 路由、设备与缓存准入、共同 Core ABI
契约见 [C4 共同准入](../../docs/frameworks/vllm033-c4-shared-admission.md)。
非目标模型在读取拓扑前返回；两种拓扑保留各自 operator、工作区与编译身份。
TP8 gfx938 仅在 Core 支持显式 provider 时使用 LightOp，否则与 gfx936 一样使用
私有 TP 算子限制 Torch prefill 临时张量；DP8 独立使用 reduced workspace。
不得伪装架构、全局开启 AITER 或改写共享 Core callable；沿用既有 kill switch。
CPU 契约不是设备、Graph、并发或完整精度验收。各候选历史服务结果、截断与
配套 Core/native 交付限制仍以本分支已有验证文档为准，不因本次修复自动转绿。

vLLM 0.33 的 LL BF16 CuteDSL router kernel 只具备 CUDA 后端资格。旧 Core 的独立预热入口可能因 HCU 的 capability 和可导入的 CUDA 绑定包误选该 JIT。宿主兼容在 `bridges/vllm_cutedsl_router.py` 收口，只修正已核对函数的可用性，保留 cached callable aliases，不修改共享 vendor cache、全局设备能力或其他 warmup。未知/已修复接口保留 Core 原实现，真实 Qwen3 MoE FULL_AND_PIECEWISE 四门用于验收。

vLLM 0.33 的 HCU Sleep 兼容逻辑位于 `bridges/vllm_sleep.py`，由 Adapter
Worker 在 `init_device` 前按 `enable_sleep_mode` 自动安装，覆盖默认 uni/mp
worker。安装必须早于官方 allocator singleton 创建，保留其类、getter 和原生
VMM 扩展。全部主机备份完成后才能解除任何 GPU 映射；恢复使用有上限的 pinned
staging 和显式异步 HIP 方向，选择性唤醒必须保留尚未恢复的分配。修改须覆盖
原版 Core、spawn worker、大分配数值、备份/传输失败重试、选择性唤醒和整模型
休眠前后生成。原生 map/unmap 失败不属于可恢复的数据传输失败。

不修改 sglang 官方代码，让社区版 sglang 直接跑在海光 HCU（HCU/DTK/HIP）上。
本仓库的价值主张：**上游 import 什么算子名，我们就提供什么算子名，内部可
路由到 triton / vendor / torch 三档实现，并对全部出口 API 做统一质量验证**。
"adapter 测试全绿 ⇒ 官方 sglang 无大问题" 是本仓库的验收标准。

## SGLang 1.0.0 的 Qwen4 解析器

`--reasoning-parser auto --tool-call-parser auto` 由 `bridges/sglang_qwen4_parsers.py` 按模型配置或官方 Jinja 模板识别。调度进程和 HTTP worker 各自注册检测器，OpenAI Chat 请求保留推理和工具边界。不要按权重目录名匹配。升级宿主时用 `tests/adapter/test_sglang_qwen4_parsers.py` 核对原生注册、导入顺序和流式解析。

## vLLM 0.33 MiniMax / GLM 迁移案例

BW1000 非量化 AITER EP：Qwen3-VL-30B-A3B-Instruct 为 EP2、128/64 专家、
H2048/N768。BW1000 复测服务真实生成通过，HumanEval 0–99 为 97/100，
请求错误和截断均为 0；这是文本子集实测，不代表多模态或 164 题成绩。
MiniMax-M2.5 BF16 为 EP8、256/32 专家、H3072/N1536。
真实生成通过，HumanEval 0–99 为 94/100（历史 95/100），请求错误 0、
截断 5。即使请求 `enable_thinking=false`，100 题仍均有 reasoning。
只验证显式 AITER、BF16 SiLU、top8、DP/PCP/SP=1 的原配方。复用 Core 的
placement 和已有 `das_hcu_aiter_ep4` 注册入口，不维护第二份按 rank 缓存的掩码。
Core 传入包含末尾哨兵的掩码长度。raw layout 查询及执行统一调用
`_vendor_mask_size`：gfx936 只计真实专家，gfx938 EP4 保留哨兵。不要在
模型准入层提前扣除哨兵。先跑 `tests/adapter/test_vllm_moe_aiter*.py`，再验证
真实 top-k、无本地命中、变输入 Graph、服务及固定题集。历史隔离测试不是
新分支验收；重复 ID 合成输入曾超阈值，不据此声称支持重复路由或 IPC 加载。

迁移 MiniMax-M3、MiniMax-M2.5 Channel INT8 或 GLM-5.3 Channel FP8 时，先读
[已验证模型的迁移方法与边界](references/validated-model-ports-v033.md)。
其中区分官方复用、双仓差量、后端 fallback 和历史精度证据，避免重复开发或扩大验收结论。

## 黄金法则（历史 bug 换来的，违反必踩坑）

当前 SGLang 迭代（2026-11-03 用户要求）：社区源码文件不改写；
以功能和精度为验收标准，性能不设门槛；每日追新推迟到其余优化完成后。
历史磁盘 text/JIT 补丁逐项迁移，不能把运行时写回源码称为“零修改”。
迁移函数绑定需测试已缓存别名和 spawn 子进程；仅换 module 属性可能遗漏
早先的 `from ... import ...`。

SGLang spawn workers must select their assigned GPU before common/host bootstrap
imports AITER or other native GPU libraries. The parent launch context carries a
private one-use device hint; preserve its yielded logical device, visibility,
existing callable aliases and parent environment on exceptions. Auxiliary
non-spawn helpers must not consume the hint as a GPU assignment. See
`docs/sglang-spawn-device.md` and `tests/adapter/test_sglang_spawn_device.py`.
The exact CPython resource-tracker helper must return before hardware detection;
it inherits the host environment but only serves a standard-library pipe. Match
the original interpreter command, without skipping normal spawn/model commands.

`dist_bc` 已以保留函数对象和私有 numpy
facade 的运行时桥替代磁盘补丁；不可重新引入 common.py 写回。
`moe_dualstream_gate` 同样已迁移为保留函数对象的运行时分支适配；
仅作用于 MoE forward 的私有 capture predicate，不能改全局 capture 状态
或临时改实例的 alt_stream；保留 skip_shared_experts 与 DeepEP 等分支。
`moe_topk_order` 核对 native grouped router 两处 sorted 关键字操作数，
仅在 GPU 私有函数副本改变对应常量，CPU 保留原副本，字节码指令不变。
在原权重归一化之前固定专家槽位，不能事后重排已归一化的权重、全局
替换 `torch.topk` 或用私有 Torch facade 绕过真实 compiler guard。
保留 compiled wrapper 及原函数已有别名；Torch 的
`_torchdynamo_orig_callable` 仍可能是带 `__wrapped__` 的包装，须定位真正
原函数，并保留其参数名、参数数量和默认值。回归必须覆盖已预热编译入口、
新进程和变输入 graph；局部重复一致不替代 CPU FP32 整模型精度门禁。
`spec_h2d_pin` 通过原函数私有 Torch facade 分配 pinned KV-lens，
保留函数对象与已有别名，不写回 eagle_utils.py。不能以固定 ring 深度
推测 DMA 已结束；使用 Torch 管理的 pinned 分配并验证多流异步复制。
`fp4_expert_load` 保留社区权重加载函数与已有别名，以私有 cast 接口
对齐 FP4→FP8 的 128×128 block 配置，并支持显式 DeepEP BF16 反量化；
不写回 fp8.py。block 元数据必须同时用于当前加载和后续 runner，
不能只改 method.weight_block_size 而让 quant_config 仍为 32×32，
也不能修改其他层共享的 checkpoint config。
`dsv4_wqkv_scale_patch` 仅扩展原加载函数两处 `name.endswith`
的参数常量，以 tuple 接纳 CT-int8 `.weight_scale`，保留原函数对象、
指令字节及 PP/MTP、异步加载、流式 buffer 与原融合路径，不写回
`deepseek_v4.py`；签名或调用位置漂移须拒绝，不能重写权重流绕开原过滤。
`jit_sources` 将 JIT `csrc/include` 的编译资产及 CUDA→HIP forwarders
生成到 adapter 的内容寻址缓存，不能写社区树或 DTK include，也不能复制
社区 Python 包或伪造模块 `__file__`。全部变换完成并校验后原子发布；
key 包含输入字节和变换实现，已有缓存损坏须拒绝。保留原
`resolve_sources` / `load_jit` 函数对象和别名，覆盖绝对/相对源路径、
默认/显式/依赖 provider 的 include。保持官方 BuildSpec/ninja/cache
与依赖追踪；量化先生成 packed shuffle 分支，再由 warp 修正 generic T。
`jit-input:` 注册仍按原 needle 白名单治理，但表示缓存中的编译数据。
`jit_fp8_ffi` 只在编译导出边界对 e4m3fn 输出做零拷贝 uint8 view；
不能把输入或 scale 一并转换，也不能改变上层 dtype 选型。保留原
cache_once factory 与已有别名，warm cache 和 cold key 均须覆盖，
签名/闭包漂移拒绝；快关通过环境注册表解析。FFI 通过不代表量化数值通过。
DSV4 的 gfx938 编译输入使用 DTK OCP 转换，避免社区软件转换在
exp8=15 过早饱和；不扩大到未验证架构或改变 gfx942/FNUZ 分支。
此类编译成功后的错误必须以独立数值和变输入 graph 回归识别。
`tools.l15_checkpoint_reference` 在隐藏 GPU、HOSTnone 的独立进程用
CPU FP32 Transformers eager 对拍真实 checkpoint smoke 的所选 token 概率。
它目前是短输入探针，不输出精度验收 passed；新 smoke 在 controller 与
worker 加载/执行前后绑定实际 checkpoint 字节，参考执行也必须匹配此清单。
历史 smoke 的缺失绑定不能靠参考时 fingerprint 倒推补齐，须明确标记
legacy-unbound。精度门禁还须补输入/长度/分布和模型族覆盖，不能把 top1 或有限 logprob
单独当成完整模型精度。
checkpoint 哈希结束还须重新读取资产字节确认一致；同 tick 的等长写入可能
保持相同 stat 元数据，不能仅依赖时间戳判断已读文件是否变化。
固定 `--profile accuracy` 另覆盖双语、512/2048 token、复用/变输入，
以 CPU FP32 的所选概率与 top-20+tail 合并分布按版本化策略验收；
必须匹配 HCU 权重字节并执行完整 eager/graph，不能把合并分布称为
全词表散度，也不能外推为其他模型/长度通过。聊天模板明确请求 list，
并在 Engine 前校验 token IDs，避免 Transformers 返回映射时误传字符串 key。
复合 checkpoint 的文本词表从 language_config / text_config 获取，
两者同时存在时按社区优先 language_config，不能读外层/视觉词表；
同一解析用于文本量化元数据，错误的嵌套类型必须拒绝，不能回退外层。
独立参考通过公开条件生成 AutoModel 入口加载并记录实际类。Qwen3.5 的
纯文本验证不外推为图像/NEXTN/量化或多卡通过，家族 cookbook 配方与
较小 checkpoint 的参数差异必须单独记录。
完整目标与证据见 `docs/l15-readiness-plan.md`。
输出层归因可显式使用 smoke 的 `--enable-fp32-lm-head`，它只转发社区
公开选项；controller、worker、实际 server info 和 CPU 参考报告必须一致。
默认保持社区默认配置，不能因局部指标改善而启用为 adapter 默认或改精度阈值。
`tools.l15_checkpoint_dtype_probe` 在隐藏 GPU 的 HOSTnone 进程，对已绑定
accuracy 请求固定同一 prompt/输出序列，比较独立 CPU FP32/BF16 eager
及 HCU 概率；记录具体输出位置、token 和三方 logprob。CPU BF16 包含
BF16 输出层，不等价于 SGLang/HCU 实现；报告仅作诊断，不输出 passed，
不能用 CPU 自身的 dtype 差异豁免原 FP32 精度门禁。
smoke 的 `--dtype float32` 仅是显式整模型精度诊断，默认仍为 BF16；
controller/worker/server 与参考报告须绑定同一执行 dtype。历史缺失字段
只能按原 BF16 默认解释。FP32 配置在原 V1 阈值内不代表 BF16 通过，
也不等同于建立了更严格的 FP32 数值策略，不能用改默认 dtype 替代定位。
真实量化启动须核对实际执行路径：config 声明或 server 的未显式设置
`quantization=None` 不足以判断路由。可用社区公开 profiler 接口获得
scheme/量化/scaled-mm/设备内核调用证据，报告绑定原始 trace 字节摘要。
CT-FP8 的组件回归必须经过真实 scheme、加载后处理与默认 padding；
仅 `apply_fp8_linear` 的非 CT、显式关闭 padding 分支不能代替。
CPU BF16 参考也受 CPU 架构/内核实现影响；跨节点比较需保留环境，
不能把不同 CPU 的 BF16 数值差异直接归因 HCU。
smoke 的 `--quantization` 只转发社区公开选项，默认仍按 checkpoint 自动检测；
controller/worker/server 及参考报告必须绑定同一显式选项。配置未声明量化
但显式在线量化的执行也须拒绝普通 CPU FP32/dtype 参考，不能据此绕过量化限制。
INT8 MoE 合成对拍须保留原地 runner 的输入副本；量化先用 FP64 检查整数与
尺度契约，FP32 reciprocal 的误差界内半整数可取相邻整数，其余须精确取整。
再用已验证整数/尺度做独立 GEMM 参考，不把浮点除法在半整数的差异误判为
graph 错误；最终输出阈值保持原样，routing 在 down-GEMM 存 BF16 前相乘。
显式 `w8a8_int8` 和自动 CT 的 Linear 都需绑定既有 `int8_scaled_mm`；
只修 CT 模块不能覆盖前者。`int8_linear` 在验证两个原方法的全局符号契约后
补 module global，保留方法和已有别名，不新增 GEMM 或改社区源码。
当前 gfx936/DTK26.10 的 W4A8 连续 GEMM COV5 兼容模块必须锁定 vendor
版本、wrapper 与实际编译源字节；不能把可执行文件包含目标架构当作能启动的证据。
`deepgemm_cov5` 通过私有 op facade 保留公共函数与缓存别名，显式 WASP1006
拒绝，其他算子继续委托原包；移除模块路径或使用已有快关跳过接入。
构建器只生成隔离编译输入，不写回 vendor/框架源码；数值、变输入 graph 与
完整 P/D 分开留证，见 `docs/glm5.3-w4a8-development.md`。
退役自研 all-reduce 后，vendor 拒绝门不得再引用其旧安装状态；
`HCU_DISABLE_OPS=aiter_ar` 必须在新解释器真实 bootstrap 中拒绝并回退 NCCL。
CPU 参考工具的单测也必须在干净 HOSTnone/隐藏 GPU 的进程执行；
GPU 全套已加载宿主时，以独立进程复测，不能放宽生产工具的隔离守卫。
量化 CPU 参考默认拒绝；显式 `--quantized-reference ct-fp8-token-channel`
仅支持已验证的 Dense Qwen3 CT channel-FP8 权重与动态 token-FP8 输入。
必须匹配 HCU 绑定字节，逐个检查全部加载 tensor 与完整 Linear 量化参数，
并观察每层实际激活 QDQ；只反量化权重不足以建立参考。保留原精度策略，
greedy 一致不能豁免分布 FAIL，不能绕过社区 CT 对整模型 FP32 的拒绝。
MoE router 的有限分数并列须遵循社区较小专家 ID 优先规则，分组选择
同样以较小组 ID 优先；覆盖 softmax、sigmoid、sqrtsoftplus，
不能用无序 `torch.topk` 的任意赢家作为参考。bias 只参与排序，
共享专家、renormalize 与 routed scaling 的原顺序保持不变；
修复须配独立标量参考及变输入 graph replay，不据此宣布整模型精度通过。
Router 的固定桶内确定性不代表跨桶或原生路由等价：Split-K 分块随 M 改变会
在相消输入上改变专家 ID。保留已验证累加顺序与准入域；sqrtsoftplus 也须保留
目标 Core 的 FP32 `1 + exp(x)` 舍入，不能用更精确的 log1p 改变零分并列。

1. **同名 ≠ 同语义**：每个垫片必须对拍参考实现（cos/rel 断言），不能只测
   "能跑不崩"。案例：rope GPT-J cache 恒为半分 [cos|sin] 布局（fbc540c）。
2. **eager 对 ≠ graph 对**：凡进 decode 链路的算子必须过 capture-replay
   变输入探针。案例：AiterCustomAllreduce 图内重放损坏（1eb038d）。
3. **GPU 路径禁主机同步**：`.item()`/`nonzero`/布尔掩码索引会毁掉 CUDA
   graph capture。
4. **高危 vendor 算子默认不信**：custom all-reduce、flash attention 这类
   "size 灵活、场景多" 的 vendor kernel，接入即配压测 + 快关。
5. **import 永不失败**：未覆盖算子在**调用时**抛带指引的 NotImplementedError。
6. **环境变量三原则**（客户反馈"变量太多"的对策）：一个手册
   （`docs/env-vars.md`）；默认自动适应（arch/wheel 探测，正确部署零
   变量）；显式设置优先且启动日志标注来源（`hcu_env.py` 注册表，
   禁止在行为接线处裸读 `os.environ`）。
7. **平台语义走 is_cuda 分支**（governance §0.5）：上游平台判定统一回答
   CUDA——新模型/新功能上游先落 CUDA 分支，追新是卡商关键路径；HCU 缺的
   NVIDIA 库符号按四级路由接（lightop → aiter → triton 先行 → 响亮 stub）；
   fp8 fnuz 等语义护栏白名单锁定不随翻。
8. **新容器先灭镜像包**：每次创建/新用容器，先把镜像自带的 sglang(das
   定制线)和 sgl_kernel/sglang_kernel 从 dist-packages 删干净再干活；
   残留会与 PYTHONPATH 的官方源/ adapter 混栈（症状：奇怪的
   ImportError 如 hcu_alloc_decode_kernel、module 解析到镜像路径）。
   清理命令见 references/cookbook-matrix.md。

9. **测试先行顺序**：算子/数学类新实现——单测先于 e2e（ref 对拍+形状矩阵
   +容差，脚手架见 references/test-suite.md 三段式）；seam/接缝类——e2e 探路
   可以，但 "one pit, one test"：探明的坑修复时必带离线复现单测，否则不予
   合入。实证对照：contig-triton/fa3-emu 单测先行 e2e 首过 vs
   moe_align/slimquant 反序付 e2e 倒查代价（governance §7 维护闭环）。

10. **tests/ 下禁止脚本级副作用**：门禁会 pytest 收集 `tests/kernels`
   与 `tests/adapter`——模块级 `sys.exit`/裸执行会让收集期直接
   INTERNALERROR（两周内两撞，ae0698b 后仍有回潮）。脚本式测试必须
   函数化 + `__main__` 守卫；新写测试一律 pytest 兼容形态。

11. **性能 bench 三分离**：跑 bench 前 GPU 空闲检查、**预热段强制**
    （冷编译曾把 triton bench 测成 0.0×，热跑实为 1.9×）、结果带环境戳
    （卡型/驱动）。断言用**相对阈值**（臂间比/历史比），不吃绝对
    tok/s——绝对值锚在别人的机器上。性能判别与晋级依据 catalog 档位
    证据门，不做无档案的"感觉变快了"。

12. **模块命名随档位走**（governance §3b，L0 `impl-naming` 执法）：具体
    实现文件 = `<op>[_<变体>]_<tier>`——tier ∈ emu/triton/cpp/fork/ref
    或 vendor 库名（aiter/lightop/dtk）；路由器/机制/门禁裸名；平台词
    （hip/cuda/rocm）不是档位；`_ref` 只准被 tests/ 引用；同族实现共享
    op 词根（mqa_logits_{emu,triton}/mqa_vendor 一眼看全家族）。加档位
    后跑 `python tools/gen_tier_matrix.py`，`docs/tier-matrix.md` 一眼
    看全"谁有哪些档、缺哪档"（L0 freshness 钉同步）。

13. **vLLM 专项后端保留官方语义**：普通 MHA/GQA 可在已验证条件下默认
    `TRITON_ATTN`，但 `use_mla` / `use_sparse` 等专项配置必须保留 `None`
    交给官方 `RocmPlatform` priority，禁止强改成普通 attention backend；
    Plugin 的普通 FlashAttention 优化也不得接管 MLA/Sparse MLA。禁止把
    `gfx936` 等 HCU 架构伪装成 CDNA3 来让单个 AITER 检查通过——平台代际会
    同时放开 FP8/GEMM/MHA/MLA 等不相关能力。只在最窄 seam 表达真实能力，
    测试至少覆盖普通、MLA、Sparse MLA 路由以及安装态 wheel 的实际 backend 日志。

14. **桥内补绑宿主算子只准 import 包面**（catalog 分档，L0
    `ops-import-depth` 执法）：`sglang.kernels.ops.<域>` 是宿主 fused-op
    的调度面（priority + capability）；`…ops.<域>.<模块>` 是模块体，import
    它等于越过 catalog 钉死一个实现——CUDA 优先 JIT 时在 HCU 上直接触发
    ninja 现编（实证：L1 kernels 段 `HCU JIT: built
    sgl_kernel_jit_activation_... in 33s`）。例外必须同行注记：`JIT 唯一实现`
    （无替代档）或 `替代档: <符号/文件>`（替代档存在但签名/调用形不覆盖）。
    守卫测试锁三面：HIP 平台语义 → 解析到 AOT（对照 CUDA → JIT）、调用后
    `load_jit` 计数为 0 且 JIT cache 无新增、档位 env（如 HCU_SILU_MUL_IMPL）
    继续生效；不能只测"绑上了"（范本：
    `tests/adapter/test_bridge_activation_rebind.py`）。

## 任务路由（做某类事之前先读对应参考文档）

### vLLM 0.33 Layer Split 配套接口

- 用目标 Core 已公开的 parser、platform KV builder 和 worker 初始化接口。
  Adapter 负责注册、准入、冲突校验和进程生命周期。Plugin 负责选择 builder、
  解释每层的 owner/接收区、在 worker 分配前应用布局。依赖方向为 Plugin → Adapter。
- `--enable-layer-split` 合入 `additional_config.hcu_layer_split`。校验
  `--additional-config` 参数顺序、冲突、静态 EPLB 共存及 worker 收到的配置。
  PCP1 的 dSpark 草稿只使用自己的配置副本。旧 Adapter 路径继续支持普通部署；
  在准备发布 Layer Split 的 wheel 或镜像时，核对两仓配套 hooks 和实际解析结果。
- 验收记录绑定最终 Adapter、Plugin、Core、算子和模型权重的实际来源。分开记录
  CPU 契约、HCU 路由及数值对拍、已准入的 Graph/前缀/SWA Replay、长输入与
  HE32、性能和正常退出。默认 RoPE 还需同版本对拍明确的 stock 路线、各算子的
  实际调用和独立快关。历史环境的通过结果按原来源保留。

vLLM 0.33/gfx936 的 C4 indexer 候选见
`docs/frameworks/vllm033-sparse-indexer.md`。复用官方 logits/top-k 和 public
metadata/OOT，不能用伪架构或全局 helper 重绑准入。Graph padding 取 host
metadata 边界并同步打包 query/weights；便利 pack/unpack wrapper 的 GPU
长度读回不可带进 capture。默认 stock；native 显式 opt-in，快关优先。
源码、安装态、spawn/fork、两层缓存和完整模型结果分别记录，不以组件晋级。
C4 缓存须遵守官方物理页 pitch：8448-byte payload 可位于8640-byte对齐页，
BLHNC/BLNHC 还可在物理块间交错其他层。只要求页内 block-flat payload
稠密、页间不重叠且 FP32 scale 对齐；不得以整张 tensor 的 is_contiguous
拒绝官方视图，也不得复制 cache 来绕过布局。设备探针覆盖官方
create_kv_cache_views 的 aligned/packed 视图、填充/其他层不变和变输入
Graph；metadata 的动态长度探针仅支持其原始 MTP1 配方。

vLLM 0.33 mHC 先读 `docs/frameworks/vllm033-mhc.md`：恢复官方既有行为归
Adapter，优先 public OOT 委托官方 Torch pre/post 和公开 IR RMS；原生签名
接受 norm 参数不证明执行了 RMS。保留已通过的官方 post/head，vendor
小批次通过不覆盖大 prefill 舍入差异。capture 后须先 replay 建立基线，
空 Graph 与非空分开。候选默认 stock；注册、两层缓存、late drift、
spawn/fork 和四质量维度须留证，CPU lifecycle 不能作为模型/设备通过。
可选 FlashMLA 的隐式默认须先探测 vendor wheel 与实际 ABI，缺失时保持 stock；
显式 native 与已发布后的失败锁存仍严格。跨 vLLM 版本的执行桥按真实 call site
适配，不在仍支持的旧宿主中无条件读取新版私有符号。packed KV 设备夹具须从
有限输入经官方 writer 生成，并以独立解码/attention 参考检查改输入 replay，
不能用随机 uint8 的 finite 断言代替合法 KV；细节见 `docs/frameworks/vllm033.md`。
注册后直接重试遇到非法策略也须锁存失败；恢复配置不得重新准入。
多个内置 owner 组合时，宿主健康边界须逐个检查；同名函数导入必须独立绑定，
避免后一次覆盖前一次。回归同时覆盖各 owner 失败和全健康路径。

### vLLM 0.33 dense FLASHMLA 的 KV dtype

Adapter 通过 Core 的 backend registry 为显式 `--attention-backend FLASHMLA`
接入 DTK dense decode。gfx936 上，BF16 模型省略 `--kv-cache-dtype` 时采用
`auto` 和 BF16 KV，也接受显式 `bfloat16`。BF16 使用 Core 的 cache 写入和
prefill，并把 MTP 的同一请求保留为一行，以原生 causal decode 校验多个 token。
见 [BF16 接入](https://github.com/HYGON-AI/adapter-das/pull/284)。

gfx936 上用 `--kv-cache-dtype fp8_e5m2` 显式选择 E5M2 KV。decode query 仍是
BF16，Adapter 负责 E5M2 的写入、prefix gather 和 MTP 展开的逐 token 因果长度。
FULL Graph 的持久 block table 按 Core 传入的对齐宽度分配，包含 manager block
到 kernel block 的展开。gfx938 的 `fp8_e4m3` 是独立的准入和验证路径。
见 [FP8 接入](https://github.com/HYGON-AI/adapter-das/pull/273)。

设备验收覆盖真实 KV 写入和跨页 prefix gather、普通 decode、MTP decode，以及
更换 Q、页表和长度后的 Graph replay。整模型验收固定 checkpoint、并行方式和
HumanEval 协议，逐项记录 BF16 与 E5M2 的分数、MTP 接受率和实际 KV dtype。

共享机制在**调用时**也必须 framework-free，不能用惰性 `from vllm import
envs` 隐藏宿主决策。模型 lifecycle 的声明/上下文/同步留在 `model_load`；
vLLM worker/executor/env-cache 覆盖查询归 `bridges.vllm_model_load`，薄 Worker
通过该公开门面调用。迁移公开路径时同步真实 Plugin 的 ABI 预检和 selector
导入，禁止共享层反向导入宿主桥作兼容壳。验证必须含双宿主 import-blocking
下的真实共享 dispatch，而不只检查 import 成功；详见
`docs/frameworks/vllm032-post-model-load.md`。

迁移配置模块到 `infra/` 时，配置发现仍须锚定 `sitecustomize.py` 旁的部署根，
不能随模块目录移动。回归从其他工作目录启动，分别用源码与实际构建的 wheel
验证根配置、cwd/显式路径优先级及坏配置拒绝，并覆盖双宿主策略解析。

vLLM public registry/extension health 修改先读 `docs/vllm-flash-registry.md`。
共享 lifecycle 机制放 `runtime_lifecycle.py`，不能长在宿主薄桥内；改动须
回归双宿主 bootstrap/import 与共享 consumer 契约，并保持真实 vLLM probes。
回归必须覆盖真实官方 selector 在 clear/foreign 后的拒绝、零实参签名预检、
精确 report/PID 绑定、sink 失败和错误格式化中实际 fork；不得只直接测 owner
checker。CPU 生命周期通过不代表 HCU 数值或模型通过。
薄 Worker 的 CPU 加载夹具应使用 CPU runner 的真实 device 设置 worker.device，
保留加载后准入和实际 fork/变更入口；缺失字段导致的失败先补齐夹具，不能跳过
生产准入、伪造 GPU 属性或删除禁止 GPU 查询/初始化的断言。
CPU selector fixtures must include every backend enum member read by the real
Adapter route, including FLASHMLA_SPARSE after sparse MLA integration. Keep the
real capability-owner checks and official delegation assertions; a missing
fixture member must not be repaired by weakening production selection.

vLLM 0.33 启动顺序夹具须隔离 FP8/INT8 输入量化等独立 provider 的安装入口，
保留被测 owner 和真实宿主失败锁存。快关默认变化后，回归同时验证未设置、
显式启用及关闭；CPU capture 标志替身仅验证派发，不能授予设备 Graph 资格。

宿主启动失败须先锁存固定拒绝，再格式化异常；`__str__` 也可能抛
`BaseException`、重入或 fork。扩展宿主先判原始 fatal 链，再安全生成唯一
FAILED 报告；诊断失败不能把已发布错误变成普通 optional，也不能把干净
optional 误判为 fatal。保留 callback 原有捕获边界，不新增恢复接口。
回归需有真实 metadata/官方 loader、安装态坏字符串、父子拒绝和重试证据；
详见 `docs/vllm-commit-fatal.md` 与测试参考。

> 全仓文档地图与失效信号清单见 `docs/reading-guide.md`（新会话先读它）。

CI 宿主标签只选择额外 HCU 车道，不排除公共检查：`sglang`/`ci-sglang`
（兼容 `ci-hcu`）与 `vllm`/`ci-vllm` 各自触发宿主车道，`ci-all` 同跑。
公共 CPU workflow 同时保留 common/bootstrap/lifecycle 契约，HOSTnone 并隐藏设备。
标签事件核对 `github.event.action`，不能把 `labeled` 当作 event_name；不同标签
的 concurrency 组隔离。完整触发矩阵与一次触发语义见 `docs/ci.md`。

vLLM L1.5 / L2 入口见 `docs/frameworks/vllm-ci-gates.md`。上游测试树只能提供
tests/fixtures，运行时仍加载已安装 DTK Core；记录并校验版本、来源及测试
指纹。空选择、漂移、超时和非预期 skip 不得报 PASS。L2 使用本次拥有的
`vllm serve` 进程组与唯一模型名，不能接管已有服务或全局 kill；锚点 smoke
不替代 HumanEval/GPQA，CPU 回归不替代 Graph 或设备数值。

vLLM 可选验收沿用上述文档及 `ci/vllm_extended.sh`。L1.6 用独立进程检查
eager/graph 与捕获数，双卡显式 DeepEP LL 在两种总控下都保留 ABI 兼容，
单项禁用须用可用的 DTK Buffer 验证原方法未变。模型升级用同一题集、设备和
权重做观察对照，输出长度变化时不计算延迟比。真实任务只使用预留设备。
DeepEP LL 遇到 RocSHMEM 初始化分配失败时，按 rank 核对 DTK 的
`duGetXdpSize` 与已安装 DeepEP 的堆大小，计入内部开销和对齐。保留原始
RDMA 容量、token 上限和显式设置。默认命令无需手动指定
`ROCSHMEM_GDR_DISABLE_XDP`。检查超出 XDP 容量、容量充足、总控关闭和
构造异常四种路径，确认环境变量在构造后恢复。设备层须加载 vLLM 通用插件，
用原始 DP8 的 1024/1025 边界验证 LL、HT、图回放和全部 rank 的数值。
Nightly 的 vLLM 任务复用本次 `vllm-build` 产物，安装前校验提交、树和 wheel 摘要。
单卡 L2 与 `vllm_parallel_models.json` 中的 TP2 / EP2 分开验收。双卡用例不降级为
单卡。新增观察任务的失败与缺失结果必须在报告和通知中可见。详见上述 CI 文档。
`vllm-numerics` 的 CPU 参考使用隐藏设备的独立解释器，固定权重字节和输入，
按各组自身生成的前缀对照。不要把独立 LightOp 探针命中计入模型调用。
vLLM 的 Top20+尾部 TV 观察策略与共享 V1 分开报告。保留 V1 超限和原始
logprob，开关间只对齐共同前缀，不能把 V2 通过解释为 V1 通过。
`vllm-readiness` 要同时核对真实回放调用、变输入、交换槽位和重复请求。


| 你要做的事 | 先读 |
|---|---|
| 新增/修改一个算子垫片或影子库 | `references/shadow-matrix.md` |
| 加一座桥（改官方代码行为：换绑/断言放宽/判定词 wrap）或新能力选位 | `docs/governance.md`（双仓判别 + 裁决链 + registry 登记） |
| 写或改任何 kernel / 测试 | `references/test-suite.md` |
| 加一个快关（kill switch） | `references/kill-switches.md` |
| 排查精度问题（输出垃圾/分叉/漂移） | `references/precision-triage.md` |
| 端到端性能优化（开箱基线/profiler 归因/算子优化需求/回归） | `references/e2e-performance.md`（细节检索个人知识库 kb，手册内有 kb:<id> 引用） |
| 评估 sglang cookbook NVIDIA 参数能否直接用 | `references/cookbook-matrix.md` |
| 加/改一个环境变量 | `docs/env-vars.md`（手册+维护规则）与 `hcu_env.py` 注册表 |
| vLLM required 启动策略 / 日志来源 | `docs/frameworks/vllm-required-extensions.md`（正常 bootstrap→common 才自动汇总；空 required 默认不单列、不得为补日志另造策略；HOSTnone 直接 general-plugin 仍 enforce，但不承诺 common 日志；须测真实两条调用链及官方 general-plugin loader/真实 metadata，不能用手动 log_summary 代替） |
| vLLM 官方 AR 的 HCU 兼容 | `docs/frameworks/vllm032-allreduce.md` + `references/kill-switches.md`（先真实 runtime ABI，再 FP8/AR/Plugin；默认不选 AR，不能继承 SGLang GraphSafe 证据或放开全局 AITER/伪装架构；注册 fused ops 不代表 fusion pass 已启用） |
| 改上游行为补丁（text patch） | `docs/governance.md` TEXT_PATCH_ALLOWLIST（L0 硬门） |
| 加/改算子档位实现文件（命名/归档） | `docs/governance.md` §3b + `python tools/gen_tier_matrix.py`（档位矩阵随 catalog 同 commit） |
| vLLM 0.32 平台、attention/MLA backend 选型 | `docs/frameworks/vllm032.md` + `docs/governance.md`（先区分普通/MLA/Sparse MLA，保持真实架构能力） |
| vLLM 0.33 升级、公开后端与版本准入 | `docs/frameworks/vllm033.md`（版本门通过不代表 ABI/设备通过；官方没有旧 fork 的 Flash 私有 hooks，须核对公开 provider 接口；INT8 专家准入不得扩大到其他格式） |
| vLLM 0.33 BF16/FP16 AITER MoE | `docs/frameworks/vllm033-aiter-moe.md`（复用平台 HCU 身份，不维护单独架构白名单；按 vendor raw 布局能力准入，启动 padding 不导入 vendor；缓存含 PID/dtype/激活/专家尺寸，缺能力拒绝、异常传播；保持 raw 权重与官方选型/Graph，CPU 架构契约不代表该卡实测通过） |
| vLLM HCU 架构清单 | `docs/frameworks/vllm033.md`（`gfx928/gfx92a/gfx936/gfx938`；身份匹配与 Core DTK 编译清单一致，provider 能力仍按各架构证据单独准入） |
| vLLM 扩展发布状态后失败 / 捕获错误后继续 / fork 健康 | `docs/vllm-commit-fatal.md` + `docs/governance.md` §7.2（干净 optional 失败仍可继续；显式 commit-fatal 不得恢复或伪装回滚） |
| 需求/任务领取 | 任务跟踪不走仓内看板（board.md 已移除），归 MR 与团队现用任务系统；协作红线见 `docs/governance.md` §7 |

## 治理闭环（改代码必走的登记链，L0 机器查）

一处行为落地，多处登记同步——**同 commit 内完成**，否则 L0 红：

1. **catalog**：BACKEND_CATALOG 加/改条目（状态机 planned/candidate/
   validated/production/broken，晋级必须有对拍+bench+A/B 证据）；
2. **env 手册**：新 env → `hcu_env.py::REGISTRY` + `docs/env-vars.md`
   行（手册在册不是可选动作）；
3. **UI 快照**：`tools/hcu_config_ui.html` 与 catalog 同 commit（快照是
   治理链最后一公里，曾吃过 a983af3 亏）；
4. **运行时注册**：行为接线用 `registry.register`（验收/排障以
   `HCU_ADAPTER_DUMP` 可见为准）。

平台语义走 is_cuda 路线的推理：judgement 层翻译、硬件层保持真（见
governance §0.5）；上游行为补丁（源码 text-patch）必须进
TEXT_PATCH_ALLOWLIST 白名单，白名单外不合法。

## 仓库结构

```
hcu_adapter/           唯一适配包：bootstrap.py 宿主探测 + common→host 分发
                       （sglang/vllm/deepinfer/none）；bridges/ = common 跨框架守卫 +
                       sglang 宿主桥顺序链（按 architecture.md §9 P1-P3 向包内
                       域桥拆分中）+ vllm 平台身份/版本门/ABI 桥，安装序列有
                       专属回归钉 tests/adapter/test_sitecustomize_sequence.py；
                       deepinfer 宿主桥与契约内核独立命名空间；包内其余为按契约
                       复用的跨宿主机制层与域桥：
                       aiter / flashinfer / flash_attn 填空+守卫 + vendor 桥
                       （quant/ar-norm/mqa/w4a16）+ fla_hcu 路由；
                       hcu_env.py REGISTRY + hcu_config.py BACKEND_CATALOG；
                       kill_switch.py HCU_DISABLE_OPS 快关注册表；
                       registry.py 运行时实现注册表（register/dump，治理 §4）
sgl_kernel/            同名影子包（sglang 的 AOT 默认内核路径；宿主 import 契约，
                       包名不可改）——elementwise/layernorm/rotary/moe/kvcacheio.py
                       triton/torch 实现；fa_varlen_triton.py 等顶层自研 triton 内核
sitecustomize.py       三行自动加载入口（governance §0 终态）；整链 hip 门控
tests/
  test_ops_cpu.py        CPU 契约面（任何机器）
  tests/kernels/         自有算子+vendor 桥契约（GPU；pytest 收集面）
  tests/adapter/         seam/编排层测试（platform_env/model_env/sitecustomize
                         序列；脚本式测试须函数化+__main__ 守卫，pytest 收集）
  tests/vendor/          高危 vendor 压测
  tests/tools/_*.py      排查探针（手动，路径可用 HCU_ADAPTER_ROOT/HCU_CKPT 覆盖）
  tests/tools/run_triage.py  精度问题四级快速定位入口
  tests/bench/           性能/并发评测（gsm8k_eval，非门禁）
ci/l1_gpu_gate.sh      一键 L1 全门（l0/cpu/kernels/adapter/l15 上游单测/
                       gates/vendor 分段；上游单测零拷贝——收集列表在此维护）
docs/governance.md     算子治理：双仓边界/裁决链/角色/注册表/catalog 状态机/
                       接入时序/共建边界/维护闭环（§7）
skills/hcu-adapter-dev/  本 skill
```

## 协作规约

- 自动化门禁 = `tests/test_ops_cpu.py` + `tests/kernels tests/adapter` +
  `tests/vendor/` + ci/l1_gpu_gate.sh 分段（pytest 可跑、断言带数值谓词）；
  `tests/tools/_*.py` 是排查工具（手动、可硬编码路径但须支持 env 覆盖）；
  `tests/tools/` 不进门禁。
- 改 kernel 必须附带或更新对应契约测试；涉及 vendor 高危面的同时更新压测
  与快关注册表，三件一起提交。
- 桥/plugin 选位与登记（先分仓、裁决链、registry.register、L0 三规则、
  四处登记同 commit）见上文治理闭环与 `docs/governance.md`（§0/§3/§7）
  ——sitecustomize 不新增实现体。
- push 前最低标准：`pytest tests/test_ops_cpu.py`（任何机器）+
  节点上 `pytest tests/kernels tests/adapter tests/vendor -k "not stress"` +
  `python tests/tools/run_triage.py --stage ops`（或直接 `bash
  ci/l1_gpu_gate.sh` 一键全门）。
- commit 信息带根因短句（参考 fbc540c / 1eb038d 风格），便于回溯 bug 类。
- 文档与代码同库同 PR：发现可复用的新坑后立即在修复所在 MR 同步更新本
  skill/对应参考文档，不等最终总结；一次性环境日志只留验证证据。README
  是指针型入口，静态资产表只活在 catalog/models.md（已立规约：README
  不维护清单、不留本地任务编号）。

Runner registry fork guards run before acquiring locks; rebuild child locks and reject inherited active registrations. Recheck process/ownership after predicates and factories, including false matches and successful returns. Regression tests cover a real fork with another parent thread holding the lock and forks inside callbacks.

MiniMax 新能力的环境治理：新功能不再引入私有 env；适用契约内的性能路径默认启用，数值 dtype/后端及制品输入使用公开配置。调试 capture/逐批布局/路由注解应从生产调用链移除；加载凭据、ABI 与同代 IPC 校验属于正确性契约，不能一并删除。参见 `docs/env-vars.md` 的 MiniMax 部署边界及独立 Plugin 的 `docs/minimax31_configuration.md`。

原生 SGLang diffusion 优先公开 OOT，保留真实 HIP 能力；不得补造 vendor
属性。独立 worker registry 与 local-rank 设备合同须实际验证；可选 provider
按既有 ABSENT/deny 表达缺失，不能让通配 stub 造成能力探测假阳性。
平台与部署见 `docs/image-dtk2610.md` §8，非分页 attention 见
`docs/dense-flashattention.md`；partial RoPE、输出布局、预导入消费者和
变输入 Graph 的回归要求见 `references/test-suite.md`。原生崩溃先定位栈，
部署规避须回到原模型验证，一次性调试过程留任务证据。

Non-MX vLLM/plugin paged MQA uses the explicit provider seam in
`docs/frameworks/vllm033-paged-mqa.md`. Do not reuse a same-named MX-only
DeepInfer provider or SGLang preshuffled reader: page64 FP8 payload plus
page-tail FP32 scales is a distinct layout. CPU contract success is not
HCU Graph/model qualification; keep the catalog candidate until those gates pass.


For the opt-in vLLM paged-MQA Triton provider, preserve the generic ABI when
native stride/alignment assumptions do not hold (especially strided lengths
and unaligned cache offsets). Core's result aliases workspace and has undefined
padding: return out-of-place masked output, test result ownership and changing
inputs under Graph replay, and never reset Core workspace state in production.
Use existing HCU_CONFIG and keep catalog/UI/tier-matrix synchronized.

When adding an opt-in candidate backend, retain the original backend ordering
for the config wizard and set the matching explicit UI default; otherwise
Enter/export can disagree with the runtime default. Test default/no-op export
and explicit candidate export separately.


### vLLM community DFly Core compatibility

See [vLLM 0.33 model paths](references/vllm033-model-paths.md) for the
GLM and DeepSeek Flash attention boundaries and the paired HY4 HiSparse route.

For HY4 Flash DFly, pin and inspect the Core from PR #68296. Stock v0.33
without DFly registration is not made compatible by a model import or by the
non-MX paged-MQA bridge. The mHC delayed-pre bridge accepts only its inspected
legacy ABI or the exact optional trailing `fn_packed=None` ABI; use dense `fn`
as the official native fallback does. Never loosen it to arbitrary `**kwargs`,
change math or advertise a packed fast path. See
`docs/frameworks/vllm033-paged-mqa.md` for this separate compatibility gate.

Core033 HiSparse target-only provider: read `docs/frameworks/vllm033-hisparse.md`.
Use the explicit `ensure_hisparse_ops()` seam and paired native build; ordinary
import must not load/JIT or inspect a device. CUDA schemas/impl are absent under
USE_ROCM, so refuse partial registration/schema drift rather than fake capability.
Metadata uses no hardware subgroup collectives; software copy groups are not
warp32 assertions. Resolve mapped pinned-host aliases and preserve async lifetime.
Keep host byte counts in `size_t` through the actual hipify build: untyped
`std::min/max` can become HIP `int` overloads and corrupt spans above 2 GiB.
DTK's `RANGE_SIZE` pointer attribute may write only 32 bits; use the inspected
`hipMemPtrGetInfo` size query while retaining registered range-start, mapped,
buffer-ID and alias-tail checks. Cover pools above 4 GiB, interior/cross-range
views and failing queries in CPU helper tests, then run native numerical and
changed-host Graph replay tests without changing Core or reducing the pool.
Carry #69057 valid-front packing for counts+attention on both resident-only and
swap paths without migrating the newer owner ABI. The target-only provider
checks cover its resident and swap paths. Use the paired HY4 profile for
DFly, host transfer and Graph qualification.

Large speculative unions must not serialize the full LRU and output plan on one
GPU thread. Preserve exact oldest-first eviction, first-reference copy masks,
duplicate cached-ID ordering and stable valid-front packing with block-uniform
scans independent of subgroup width. Keep previously admitted LDS capacities;
scan scratch that cannot fit uses a stream-owned device allocation. Include the 4 x 2051
QSA / 8256-slot changed-input Graph case. Benchmark scattered and sequential
selections at BS8 and BS64 on the same card; report the resolver, transfers and
model throughput separately. Reconcile
Kineto Graph gaps with CUDA-event timings: a long resolver can be missing from
the visible kernel table. Use the relative benchmark and changed-input Graph
regressions in `tests/kernels/hisparse` before model performance/accuracy gates.
Installed gfx936 results, exact scope and server/client commands are retained in
`docs/validation/hy4-hisparse-block-parallel-gfx936.md`; do not generalize a
resident-versus-swapped comparison or native event ratios to all model workloads.


For sparse FlashMLA provider drift, compare the vendor wrapper's actual sparse
branch before admitting optional MSA parameters. Retain the exact sparse prefix,
defaults and parameter kinds; accept only the audited optional tail, reject
unknown/required additions, and keep public backend ownership and kill switches.
Run both signature negatives and the real BF16/packed-FP8 changed-input Graph
checks; an ABI repair does not qualify a GLM/HY4 model or its accuracy.

For Core DSA consumers, trace direct free-function calls as well as CustomOp
instances. An OOT class does not cover a bypassing fused attention method.
Bind only a private consumer namespace at construction, retain the original
capture decorator and Core top-k/metadata, and reject foreign consumers. Check
actual paged-provider signatures: the official Triton launcher has no vendor
cache_layout keyword. Test native prefill, ragged MTP and changed-input Graph.

### vLLM 0.33 strict preload

See [stock Core and HCU IPC](../../docs/frameworks/vllm033-strict-preload.md).
Keep the CLI spawn entry and the public unquantized OOT in Adapter. The
optional Plugin owns the producer, loader, fingerprint, PLE transfer and
engine-local scratch. Test the installed Core directly, including the original
draft-routing helper and child plugin discovery. A patched Core from an older
qualification cannot validate this route.

### GLM SlimQuant MTP packed-KV draft routing

For gfx936/gfx938 GLM DSA with FLASHMLA_SPARSE and fp8_ds_mla, select the existing Core DeepSeekMTPModel on a private draft HF configuration copy. The platform DeepseekV32MTPModel uses an AMD-specific sparse reader that does not consume the packed 656-byte KV record (512 FP8 NoPE bytes, 16 scale bytes, 128 BF16 RoPE bytes). Preserving only MRV1 tuple recognition does not qualify the cache layout. Do not rewrite the tuple method, global registry or original shared HF config. Unknown draft architectures must fail before target config mutation. Main/draft cache and indexer metadata remain Core-owned.

Regression: tests/adapter/test_glm_flashmla_cpu.py exercises real configure, private config ownership, foreign-draft rejection and real Core MRV1 function body. With VLLM_TARGET_ROOT it audits the actual registry/source chain and the 99/100-page layout counterexamples. Each PR branch: 6 CPU tests passed against source snapshots from pinned Core6d95a597b8; also passed against official4ba787ec. This is a source/config contract check, not full live ModelRegistry/backend construction, HCU attention execution, Graph or model accuracy qualification. Rerun target service/MTP3 and HumanEval after deployment; prior model scores do not validate this changed draft route.

GLM4 BF16 NN uses the existing synchronous post-model-load seam, not a new platform bridge. See [paired Plugin layout/rollback validation](../../docs/frameworks/vllm033-glm4-nn.md). The Adapter addition only registers the existing HCU_DISABLE_OPS key glm4_linear_nn.

vLLM 0.33 自有 all-to-all provider 经
[平台注册桥](../../docs/frameworks/vllm033-all2all-providers.md)接入。
保留未注册后端的官方 communicator；具体传输实现属于 Plugin，不修改 Core。

## vLLM 0.33 Qwen3-ASR WAV fallback

`hcu_adapter.bridges.vllm_audio` is the runtime owner for the narrow container
compatibility case where vLLM 0.33 receives WAV `BytesIO` audio but the image
has none of `torchcodec`, `soundfile`, or a usable PyAV decoder. The bridge is
installed from `hcu_runtime_plugin()` before vLLM serving imports the
transcription path. It decodes PCM WAV with the standard-library `wave` module,
supports 8/16/24/32-bit samples and performs optional mono conversion.
Use Core's `resample_audio_torchaudio` to retain its thread and oneDNN guards.
For a known target rate, check the float32 output byte budget and the
1,048,576-coefficient filter limit (4 MiB per FP32 grid) before reading PCM.
For native-rate WAV input, carry the original byte allowance to the model's
parser and check both limits before Core resamples the fallback tuple. Non-WAV
inputs remain on vLLM's original loader; decode-size and duration limits remain
fail-closed.

Validated checkpoint and command:

```text
/llm-models-2/Qwen/Qwen3-ASR-1.7B
vllm serve /llm-models-2/Qwen/Qwen3-ASR-1.7B --host 127.0.0.1 --port 8253 --trust-remote-code --tensor-parallel-size 1 --dtype bfloat16 --attention-backend FLASH_ATTN --no-enable-prefix-caching --max-num-batched-tokens 16384 --max-num-seqs 64
```

The service returned a non-empty transcription with zero request errors. The
fixed English audio set measured WER `2/36 = 5.56%`; no Chinese audio was
present, so CER is not applicable. This bridge does not install packages or
modify vLLM's shared installation.

### Mooncake and PP with speculative decoding

- Use the upstream MooncakeConnector for ordinary P/D. Check which class now owns scheduler and worker creation, request metadata, transfer planning, registration and teardown on each rebase. Reuse the upstream planner when it already coalesces contiguous runs. Qualify custom PCP/PD independently.
- On isolated endpoints, compare a new long prompt through the upstream proxy and a standalone reference. Require matching content, positive transfer bytes and count, external KV at decode, and no receive, transfer or expiry errors. Record the backend, protocol, host count, KV format and graph mode. A same-host test does not establish cross-host RDMA performance or Mooncake Store coverage.
- Use the adapter's `python -m tools.vllm_mooncake_probe --help` for the live gate. Preserve nonzero exits and skipped device tests as incomplete. For PP2+MTP3 record both PP ranks, drafts, three draft tokens per draft, accepted tokens by position and actual graph dispatches. Keep precision results separate from smoke gates.

### v0.36 cache and mHC checks

- Check `FLASHMLA` (dense) and `FLASHMLA_SPARSE` by their upstream registry names. Capture the real layer summary, BF16 computation, cache storage, graph dispatch and generation separately. A raw package probe does not qualify an engine.
- On gfx936 qualify the Torch mHC route independently of gfx938. A TileLang import does not establish support for packed BF16 instructions. Check the global switch, operation opt-out and startup without overrides.
- Retain the v0.36 compressor planner and its complete speculative ring tail. Test empty leading chunks with the last request still active, zero local tokens, multiple requests, rollback of every draft position, and a two-process collective. Check the new `get_kv_cache_config().spec` and manager separately. Review constructor changes and class hooks before updating source guards.

### v0.36 sparse prefill, EPLB and HY4

- Preserve the upstream sparse BF16 query dispatcher. Check its prefill and FP8 decode calls separately. Exercise both QK dimensions and reject unsupported combinations. For GLM5Next verify local FP8 Kpool selection on gfx938 TP4 and gfx936 TP8, including unsupported architectures, transfer modes and the global off switch. Require real graph warmup and decode after loading weights.
- Resolve model, decoder and attention types through the upstream class hooks. Test fused indexer weights on both load and reload. Use upstream post-load finalization and EplbStats to verify expert placement, with statistical collection on and off.
- Track source, portable, device and end-to-end jobs independently. Record collection errors before counting tests. For KV migration review both layer specs and group manager policies, including draft ownership. Check preload imports against the actual release before testing IPC.

### Graph replay gate for pooled sparse attention

- Instantiate the HCU metadata builder with and without HiSparse, PCP and DCP. Read HiSparse state from the upstream attention configuration. Test ordinary and draft decode separately.
- On a device, replay the same captured graph with new lengths including an empty row, a full page and a partial page. Validate both 32- and 64-pool pages against the upstream unpacked FP8 result with the same page permutation, scales and padding. A host scalar read during capture is a failure. Preserve the native graph policy in the serving command.
- Report device logits, engine graph capture and end-to-end generation separately. Keep cross-architecture evidence separate.

### v0.36 KV and end-to-end upgrade checks

- Keep native KV planning, scheduler projection, detached checkpoints and draft placement. Verify mixed groups and independent pools, checkpoint alignment, preemption and chunk continuation. A resumed request is in scheduled_new_reqs. Apply a per-request chunk cap before Core clips the boundary for MTP.
- Exercise Mooncake with the native transfer backend and 1D contiguous uint64 columns. Test sender expiration, cancellation, multiple peers, memory re-registration and completion queues. A loopback CPU test complements the separate physical transfer and model check.
- Reproduce production graph mode first. For a template forcing thinking, score only the final answer after the closing tag. Count truncations and invalid answers in the denominator. Label a forced end-of-thinking prefix as a separate completions diagnostic. Compare eager with the same weights, prompts, frontend, KV dtype and sampling settings.

### HCU validation placement and native preload

- Run FP8 **weight** checkpoints only on gfx938. Never start one on gfx936. Inspect quantization_config (including text_config) and safetensors weight dtypes before allocating devices. A BF16 compute dtype or model name alone does not imply BF16 weights. Run BF16, W4A8 (integer weights) and INT8 checkpoints on both gfx936 and gfx938. Do not confuse 8-bit activations or KV with FP8 weights.
- KV cache precision is independent. Test BF16 weights with fp8_e5m2 KV on gfx928/gfx936 and fp8_e4m3 KV on gfx92a/gfx938/gfx946 when available. Use fp8_ds_mla only with a compatible backend and checkpoint. Keep gfx946 pending until toolchain and hardware validation.
- Prefer upstream vllm preload and --load-format ipc_cache. Verify both metadata and shared backing storage, daemon lifetime, and worker cleanup. Keep host-only test isolation out of serve commands. Record device, weight type, KV type, graph mode, CLI and measured results in the existing PR.

- Use inference-cookbook-das 0.28.1 for model ideas only. Resolve CLI options and actual defaults against the installed 0.36 release. Keep normal serve examples free of HCU_ADAPTER_HOST, VLLM_PLUGINS and redundant card masks. Prefer BF16 compute and default graph mode. Record actual graph dispatch and the upstream reason for any fallback. Label isolated CI controls and eager diagnostics separately.

- On 0.36, test actual cache bytes before accepting Triton E5M2. Use distinct K/V scales, padded slots and changed-input graph replay. E4M3 and E5M2 both encode ±2 identically. Check values like 1 and −4 and compare generation with BF16 and local FlashAttention.
- Separate checkpoint format from expert execution. For packed, symmetric, per-channel CT INT4 weights with dynamic token INT8 activations, the generic HCU path expands codes once and uses Core INT8 MoE. Budget one byte per expert weight instead of half a byte. Confirm the resolved backend in the layer summary. Do not report native packed execution or throughput from this fallback.

### Offline EPLB, fake fill and synthetic speculation

- Prefer Core initial_placement with rebalance=false when the loader supports it. Verify EP world, model layer IDs, replica multiplicity, a map round trip and changed-input HCU graph replay. Keep existing hcu_static_eplb for dedicated loaders, separate from --enable-eplb. Do not use map-only checks as model qualification.
- Use Core DecodeBenchConnector for synthetic KV. Compare external KV, local compute and local hit deltas, with fresh prompts each run. Separately run uneven prefills on DP + EP with idle ranks. Confirm actual DeepEP backend and health.
- Use Core synthetic rejection sampling. For MTP3 [1,1,0], check per-position accepted counters, total accepted tokens, drafts and draft tokens. A target average length includes the bonus token. Never mix these runs into HumanEval scores.

### vLLM 0.36 Worker and upgrade checks

- Run the upstream gate with its model root. Count JUnit executions and list blocking and observation groups separately. The expanded gfx938 run covered 21 groups and 176 executions, including the 9 synthetic acceptance and 42 DecodeBench tests. Keep simulation separate from model accuracy.
- Keep module-level WeightReloadValidator in Core. Packed quant methods need a Worker check before checkpoint, kernel and transfer writes. Exercise target and draft selection and verify rejected updates leave the iterator, parameters and engine state intact. Run tests/adapter/test_model_mutation.py in the vLLM host lane.

### 0.36 INT8 dispatch verification

- Keep Triton tuning arguments and nonempty azp/azp_adj on the native path. Accept only omitted or explicitly null corrections after checking the signature. Both the host bridge and optional Plugin route use requires_native_scaled_mm.
- On gfx938 run tests/tools/_probe_vllm_scaled_mm_lightop.py with --output pointing to a fresh directory. Verify the dispatch observation, output error and changed-input graph replay separately. Vendor-eligible shapes are not a call count. The mixed INT8/FP8 probe belongs on gfx938. Test the master switch and malformed calls with tests/adapter/test_vllm_scaled_mm_bridge.py.

### v0.36 HiSparse registration and capacity

- Validate the four Core cache schemas and HIP dispatch before enabling HiSparse. Never load the legacy fragment into a Core 0.36 process, including when the Core wheel is incomplete.
- For QSA, ask Core to check the shared memory requirement before graph capture. Exercise a small Core case and the 10752-slot, 4 × 2051 union on a 64 KiB HCU. Only the latter needs the HCU global hash resolver in its own namespace. Keep Core gather and test changing resident and host rows on replay.
- Run the CPU provider tests and build both native fragments. Check installed wheels in fresh processes, including the disabled-op path. A valid schema alone cannot certify numerical results or device launch capacity.

### Cross-node Mooncake evidence

- Check the active HCA, link layer, source route and GID on each host before serving. Test RDMA read and write in both directions inside the intended containers. A RoCEv2 port uses Ethernet even when verbs reports transport IB.
- For P/D, use one fresh request, a standalone reference and isolated P/D counters. Require an exact answer match, completed KV transfers, external tokens and no failed or expired requests. Correlate the local HCA counter with the Engine's protocol and device logs. A busy shared port alone does not identify the transfer.
- Compare HumanEval at the same concurrency and cache state. Report both results and failing task IDs. Keep device tests and model acceptance separate.

## vLLM 0.36 权重加载和升级验证

- 日常使用官方 `vllm serve /models/Qwen3-8B`。不要默认加加载参数、平台选择变量或可见卡掩码。CI 仅在隔离并发作业时指定分配的卡。按实际挂载点确认文件系统，不能根据目录名或卡型猜测。
- 对同一个 checkpoint、精度、TP、图模式和 KV 预算轮换四组。默认不传参数，多线程只传 `--model-loader-extra-config '{"enable_multithread_load":true}'`，预取只传 `--safetensors-load-strategy prefetch`，顺序读只传 `--safetensors-load-strategy eager`。多线程默认 8 个线程，受分片数限制。禁止与 prefetch 或 eager 组合。加载 eager 不关闭图，不能换成 `--enforce-eager`。
- 本地 NVMe 保留默认。两台机器 Qwen3-8B 的 8 线程比预取快 0.01–0.72 秒，35B MoE 换卡后排序会反转。ParaStor 上 8B 预取约 137–140 秒，多线程约 140–185 秒，主机内存足够时优先试顺序读（11–17 秒）。按并发 rank、同时启动实例和最大分片预留主机内存。更换文件系统、存储负载、分片或版本后重测。
- 区分权重读取、模型初始化、编译、就绪和第一条有效回复。记录实际命中日志、缓存冷热和 HumanEval 32 逐题差异，不能相加重叠阶段或把预取线程耗时当权重耗时。单次最快不改变全局默认。新策略必须通过同一批功能和精度检查。
- 同配置复用一个服务完成健康检查、短长请求、图回放和精度。不同配置同时占用独立空闲卡，避免共享盘被并发读取压满。多轮同权重且显存充足可复用官方 `vllm preload` 和 `--load-format ipc_cache`。校验命中、禁用静默回退、单列守护进程初始化时间，结束时只回收本作业的服务、守护进程和私有缓存。
