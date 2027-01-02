---
name: hcu-adapter-dev
description: hcu-sglang-adapter 仓库开发规约：算子垫片/影子库新增、三档实现策略、自动化测试要求、高危算子快关与精度定位流程、sglang cookbook (NVIDIA 参数) 直接支持的降级矩阵。改这个仓库的任何代码前先读本 skill。
---

# hcu-sglang-adapter 开发规约

## 海光 HCU 升级到 vLLM 0.36

- 混合量化要分别检查量化层和排除量化的层。两者都要按 Core 核对激活顺序、
  限幅位置和默认值。按本机后端能力选择实现，不可用普通 SiLU 替代带限幅的激活。
  用覆盖上下界的输入对照数值，再改变输入做图回放。
- Core 日志里的服务名可以不带引号。回归要包含数字开头的随机后缀，
  比如 0b3d。解析后仍须逐字核对原始服务名并拒绝重复字段。
- 升级 Transformers 时，核对 compressed-tensors 的加载开关是否改变语义。
  CPU 量化参考要逐张量核对解压后的权重，并记录真实前向的动态激活量化调用。
  仅得到普通浮点 Linear 不能作为量化精度证据。
- 每次修复先从复现点追到 Core 契约，列出 Adapter 和 Plugin 内所有同类调用者、
  旁路与回退。公共判断集中处理，核对准入、准备、实际执行、图回放与重载使用
  同一语义。用原反例、另一共享调用者和总控关闭场景回归。MR 中写明覆盖范围、
  不适用的接口依据和未测组合，不能把单个模型通过推断为全量支持。
- 实测规模只写进验证记录。公共能力按分片后维度、布局、通信组和后端查询结果
  判断。不能将一次 TP8 成功变成只允许 TP8，也不能用模型名替代能力检查。
  保留有依据的算法和通信约束，说明失败原因。用不同合法并行度及不合法分片回归。
- 评测前核对官方模型卡和随权重发布的聊天模板。默认思考沿用默认值，固定模式
  不传切换参数。按实际输出核对推理内容，不能统一强制开启或要求所有模型都有思考。
  默认不思考的模型另测思考模式时，按模板支持的等级传递请求级 `reasoning_effort`。
  核对 EvalScope 顶层、`extra_body` 与模板参数是否一致，逐题检查真实思考证据。
  两种模式分别采集指标、判题和记录命令，不能将默认成绩计入思考组。
  用服务实际上下文扣除模板化输入后确定输出预算。PD 同时核实两端，优先通过
  vllm-router 验证直连对照和 Mooncake 传输，再单独采集评测窗口。
- Rust 图验收同时启用 `--cudagraph-metrics` 和
  `--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker`。
  启动前在各节点验证工具可导入，缺少调度证据时仅记录精度。发布命令省略采集参数。
- 新增或改名 `tests/adapter` 文件时，同一提交更新 `tests/manifests/cpu_contracts.json`。
  无卡用例列入 `cpu`，需设备的列入 `gpu` 并写明原因。提交前用候选文件集执行
  `python ci/l0_gate.py` 和对应测试，确认实际收集，不能把跳过计为通过。
- 排卡前先对照验证清单、`config.json`、量化配置和权重索引。跨目录别名核实分片来源，
  有疑问时比对分片摘要。不同量化格式分列，不能凭同名或别名沿用成绩。
  同一权重只计一次，按前端、并行、算子路径和所需设备能力查缺口。换机器、卡或包
  先复核环境。首轮并行补缺项、失败项和改动相关回归，不重复已通过的组合。
  首轮修复并验收后，重新拉取两仓最新分支、构建并隔离安装。第二轮复用首轮
  原始命令、卡型、并行拓扑、模板和采样参数，HumanEval 64 题、并发 64。
  分轮核对提交、逐题差异、图调度、前缀命中、草稿接受及退出。配置变更单列，
  不能覆盖首轮记录或算作同条件复测。
- 每台机器、每个容器先从远端核对两仓目标提交和修复所在分支，报告 MR 前复查。
  分开记录验证工具、Core、Adapter、Plugin 的版本。保留历史结果的原提交归属，
  基线、候选补丁和正式 MR 分开记账。
- 启动前在服务实际目录和环境核对 `vllm` 入口解释器、模块导入路径及两仓源码、
  wheel、安装目录的文件清单和内容。用对应提交的干净归档，记录完整 SHA、wheel
  SHA256 和核对结果。仅有安装成功、版本号相同或切换了虚拟环境均不足以验收。
  来源不符或无法证明时停止该组，排除旧源码和镜像包遮蔽，重新安装并核对后再跑。
  各节点都通过后才启动多机服务。相同规则适用于关闭总控、Rust 和退出对照。
  使用 [MR 实测版本预检](../../docs/frameworks/vllm-ci-gates.md#mr-实测版本预检)
  保存核验记录。核对真实服务环境时不能只用隔离模式排查。
  对照源码和已安装包跑单测时，启动钩子可能在 pytest 收集前已预加载旧包。
  在执行测试的同一解释器核对目标模块的实际文件和摘要。仅校验工作目录不足以证明导入来源。
- 单卡 KV 验收按每个服务的初始化记录绑定 EngineCore 进程和完整语言层集合。
  只认可唯一的顶层 dtype 与 kv_cache_dtype。异进程整表、重复字段、嵌套或
  字符串里的同名字段都不能代替本轮的配置。多卡继续按实际 Worker 拓扑验证。
- 显式 MoE 选型只取同一引擎唯一的顶层 `kernel_config` 中直接声明的
  `moe_backend`。草稿、嵌套配置和相邻字段不能代替主干。核对 AITER 层表时，
  主干与草稿都要对应同一个顶层模型路径。用字段冲突和合法嵌套两类日志回归。
- 工具验收区分直接给参数和先计算再调用。失败时保存首轮结果与固定的错误类别，
  不回显函数名、原始参数、回答或思考内容。流式和非流式都拒绝重复 JSON 字段，
  校验参数名称、类型和数值。直接给参或同配置复查成功不能覆盖首轮失败。
- 新模板、量化副本或自动调用缺失时，用 `--check-tool-render` 将 Core 默认
  `/tokenize` 的结果与生成请求的输入 token 逐项核对，不要求开启额外路由。
  保持消息不变，分别改变函数名和参数名。三组 token 序列须两两不同，原请求
  再次分词须与首次一致。仅比较长度或检查响应回显的工具定义不算输入证据。
  多模态模板替换后还要验证图像请求。单独记录模板来源、服务参数和原模板结果。
- 非量化 MoE 在分配权重前同时检查配置和实际层的路由语义。显式 AITER
  不支持的语义要明确拒绝。自动模式即便打开了 AITER 环境开关也要能回退。
  用独立配置请求 Core 选择相应的 Triton 实现，确认实际专家类、首次分配和
  后续相邻层，不能改写共享配置，不能重复初始化已经建好的层。
- Python 和 Rust 分开验证主干与草稿退出。检查原生图字典及可分段图持有者，
  特别覆盖纯 PIECEWISE 的预填充节点。按管理器去重，在通信组销毁前同步并
  调用 Core 释放入口。保留返回码、强杀或泄漏告警和显存复查结果。
- 独立运行官方 Rust 启动命令和带 Worker 探针的诊断命令。先查安装包路径及
  版本，避免旧源码遮蔽。跨前端、跨时间窗口不能合并图统计或评测结果。
  用与服务相同的解释器和搜索路径检查两个包的实际导入文件。只用 `python -I`
  查版本可能掩盖旧的 `PYTHONPATH`。即使省略 `--expected-frontend`，也要按
  Rust 访问日志和启动记录核对统计来源。缺调度表时保留未通过并给出探针参数。
- Rust 报多模态占位符缺失时，先核对权重配置、处理器和完整路径。用同一
  `vllm-rs render` 和同一权重做[路径对照](../../docs/frameworks/vllm-ci-gates.md#rust-path-check)。
  仅已确认为纯文本的对照允许用 `--language-model-only`。不要按模型名批量
  改参数，也不要将渲染就绪计为推理、图回放或精度通过。
- Rust 图对照同时覆盖 Core 默认参数和显式编译配置。只读拓扑时可识别
  Core 的动态形状枚举，仍须核对原始启动记录、并行维度和输出进程。
  区分探针解析失败与真实 token 分歧。同分但选词不同仍按 G5 失败处理。
- FlashMLA 安装顺序测试隔离无关的注册项，轮换执行预填充和解码文件核对结果。
  临时注册表退出时不能留下指向它的全局发布状态，生产的所有权检查要保留。
- EvalScope 按窗口验收图回放时，Python 首张新增聚合表可能包含窗口前的调度。校验表中每行和模式，但只用后续完整表证明本轮所需的图模式。验证 FULL_AND_PIECEWISE 时让短预填充分布在多个统计周期，优先调整客户端并发，保留服务容量。区分仅首表出现、完全未观察到和 worker 明确降级，三者均不能算通过。短探针在取快照前排空统计，Rust 逐次日志按实际进程验收，保留首条记录。
- 分层 Mooncake 的 MTP 解码角色与完整双图分别判定。角色检查只可容许唯一缺项为 PIECEWISE，仍须有窗口内符合草稿宽度的 FULL 且无 NONE。按结构化字段判断，不匹配诊断文案。验证首表有无 PIECEWISE 不改变角色判定，混入降级或无效统计必须失败。
- 主干和草稿的后端证据要来自语言层，不能用视觉层的 FLASH_ATTN 代替 QSA。
- CI 按实际宿主划分。真实 Core ABI 用例归 vLLM，核对 SGLang 普通和独立进程两处收集以及 vLLM 的唯一执行归属。SGLang 启动只检验自身路由。历史 wrapper 使用本地 fixture，不依赖已安装的 vLLM。

- 保留用户显式选择，让 Core 验证真实层参数。仅在提供者已注册、总控和算子开关
  开启且 Core 认可层配置时，自动选择才优先 FLASHMLA_SPARSE。保留 E5M2 的
  独立缓存布局，分别核对默认、显式及回退路径。

- **避免冗余操作**。先核对官方默认值、镜像预装包和现有 CI 步骤。
  新增下载、构建、安装或检查前，说明已有流程缺什么。同一环境复用已核验的结果，
  换容器或产物后重新核验。仅在确认缺包时按目标版本从受信源补装并复查。
  版本不符或导入路径被覆盖时先定位原因，禁止用重复安装掩盖问题。
- SGLang 读 `ci/ci_docker_image`。vLLM 从
  `HARBOR_SITE` 和 `ci/line_card.json` 中的 `targets.vllm` 读取仓库和版本，
  复用现有 Daily 标签。每轮只解析一次，单宿主任务只读对应配置。
  禁止写死镜像地址、日期或摘要。
  构建和验收前执行
  `HCU_ADAPTER_HOST=none python3 -I ci/vllm_runtime_check.py`。构建成功只证明 Adapter
  产物可用，Core 环境错误单独报告。
- 仅 L1 宿主发现测试隔离 Plugin 的已安装入口，L1.5、模型、精度及通信保留 Plugin。
  手动复测 L1 保留仓库文档（含 `docs/env-vars.md`），按目标工作流设置超时倍率，整轮独立汇总。
  SGLang 两个测试段移交依赖 Core 的用例时，混合文件精确到测试函数，必须验证
  `tools.vllm_lane` 的实际执行清单、原生参数组和各卡型归属。保留失败与缺报告判定。
  新增、重命名或删除混合文件中的测试时，同步更新 `sglang_lane_vllm_host_exclusions.txt`。
  运行 `python -m pytest -q tests/adapter/test_ci_vllm_lane.py`，核对旧名称和遗漏的
  Core 导入。还要核对辅助函数和算子模块的间接依赖，例如用 CPU 张量验证工作区时，
  若算子模块导入 `vllm.triton_utils`，用例仍归 vLLM 宿主执行。每次新增用例后重跑
  归属检查，并在真实 Core 中执行对应节点，不能复用新增前的门禁结果。

- **服务验收必须使用指定的安装包**。Rust 默认图只提供图统计模块，不把仓库根目录
  注入服务搜索路径。分别验证普通 CLI、Mooncake 与 Preload 客户端，保留外部 SDK。
  以实际 Worker 和 EngineCore 的导入位置核对版本。区分引擎启动超时、退出时强杀、
  残留进程、HCU 设备异常和 nanobind 引用告警。遇到 `KERNEL VMFault` 或
  `Invalid address access` 必须判失败并保留请求记录。仅凭主进程返回 0 或显存恢复不可判为正常退出。
  检查原始 stderr，禁止过滤告警。诊断回调与无插桩复测分别保留记录。

- **按 TP 组的普通 AllReduce 判断 AITER 资格**。沿用 Core 的通信组和后备链。
  禁止根据 `-tp` 的数值、模型名或 `--moe-backend aiter` 全局打开 AITER。
  仅限有实际归约的本机多卡 TP 组。核对 IPC 拓扑、数据类型、布局及本地包判断，
  不扩大到 EP、ETP、跨节点、其他集合通信或融合归约。
- 当前通过 `HCU_AITER_AR=1` 单独验证。普通归约启用后，默认分发上限为 8 MiB。
  常规命令省略 `AITER_AR_MAX_SIZE_MB`，保留显式上限和供应商缓冲区。
  `VLLM_HCU_USE_CUSTOM_OPS=0` 优先于启用请求。尊重算子关闭、官方子开关、
  `--disable-custom-all-reduce` 和批次不变限制，不在不兼容组合中强启。
- 变更默认行为前，至少验证 8 MiB 及其前后各 16 字节的选路、变输入图重放、
  真实调用数和后备路径。另跑整模 eager 与默认图 G5。单次延时、初始化日志和
  候选后端列表均不能证明每次调用都走 AITER。

- 部署验证优先使用 `--max-model-len -1`，记录实际解析的最大长度、KV 容量与
  长输入边界。若无法自动推导，在模型支持范围内按卡型和并行布局搜索可稳定运行的
  最大值。先按官方默认值验证，再分别增大 `--max-num-seqs` 和
  `--max-num-batched-tokens`，核对两者同时生效、默认图捕获、长请求、并发压力、
  显存余量、抢占和延时。小预算仅作诊断，不得把调度上限当作实测并发。

- 稀疏 MLA 必须从主干和 MTP 的实际构造入口验证。先核对声明的缓存能力、
  显式后端和总开关，再让 Core 根据每层的有效 KV 类型选择。用
  `--kv-cache-dtype-skip-layers 0` 同时覆盖跳过层和量化层，核对后端、
  元数据构造器、查询精度和读写格式。双缓存场景还要交换两路格式并改变页表重放图。
  单独调用平台选择器无法证明构造过程走到了该选择器。

- **稠密 MLA 优先实测本机 FlashMLA**。适用的模型和卡型使用官方参数
  `--attention-backend FLASHMLA`，含 DeepSeek R1 的 TP、EP、DCP2 和 MTP3。
  `TRITON_MLA` 作为原生对照单独运行。禁止把 Triton 的结果写成 FlashMLA 通过。
  按本机算子检查 KV 格式、页长、分片、LSE 和多 token 解码。当前稠密 DCP2
  使用 BF16 计算和默认 BF16 KV。遇到不支持的组合，记录限制与复现命令。
  混合精度用 `--kv-cache-dtype-skip-layers 0` 覆盖 BF16 与 FP8 两种建层顺序。
  保持同一注册所有者，逐层核对 KV 规格、解码实现、元数据构造器和并行能力。
  不支持的格式或并行方式必须在注册和安装全局钩子前拒绝，检查失败前后对象一致。
  总控关闭时 BF16、E4M3 走原生 Triton，E5M2 保留必要的缓存兼容路径。
- 检查同一服务、同一 Worker 的主干及启用的 MTP 层表，核对实际后端与显式请求。
  DCP2 探针按 Core 的 AttentionConfig 解析命令行参数。省略或任意大小写的
  `auto` 均从实际层表取值。只有命令行名称可以忽略大小写，实际层表仍须完整、
  规范且主干与草稿一致。核对草稿显式覆盖、KV 格式与分组后端优先级。
  拼写错误、借用其他 Worker 的层表或混用稀疏后端均应失败。
  对照官方配方和安装版本选择图模式。若显式使用 `FULL_DECODE_ONLY`，
  查同一服务窗口内的 FULL 调度，允许混合批次 NONE。不得混用其他图模式的
  输出，也不要把该配置推广为所有模型的默认值。
  验证本地 Flash Attention 时只在主干设置 `--attention-backend FLASH_ATTN`，
  MTP 沿用主干。保留不指定后端的对照用例。混合模型只检查全注意力层，
  线性注意力层单独验证。
  保持官方自动选择与总控语义。不得按模型名强制切换。预填充显示 `FLASH_ATTN`、
  仅导入本地包或仅捕获图均不足以证明解码命中。另验真实请求和图调度。
  稀疏 MLA 独立验证 `--attention-backend FLASHMLA_SPARSE`，不得混用两类 KV 布局。
- 验证 FlashMLA 稀疏解码时，按实际输入探测调度表与分片前缀和，禁止按包日期或行数硬编码。
  两者齐全时逐项对照。两者均为空时，独立核对 Triton 计划并实测原生调度的变长图回放，
  按有效行逐位比对输出。仅缺一个字段、类型或形状异常均应失败。

- **权重热更新必须归还借用的 KV 显存**。主干与草稿都要测跨批权重和尺度、
  缺配对张量、接收异常、结束异常及重试。沿用 Core 的更新结束逻辑，
  检查缓存重新提交、显存上限恢复和目标重置各执行一次。失败后保留未完成标记，
  直到同一目标重试成功。只重置更新标记或清空暂存张量不算通过。

- **AITER MoE 自动选路是强制要求**。普通路径的 `--moe-backend aiter` 只指定本地
  AITER。不得按模型名或精度写死内部方案。主干、草稿与其他模型统一按生效配置、
  实际卡型、分片维度和 token 数调用 `aiter.moe.get_aiter_moe_config`，首次查询
  省略 `spec_sol_type` 或传 `None`。保持 Core 的 `auto`、显式其他后端和总控语义。
  本轮本地包逐通道 W8A8、FP8 为 `ASM → MOE_C → Triton`，W4A8 为
  `MOE_C → Triton`。这是该版本的查询顺序，升级时重新核对，禁止在调用方复制排序。
- 重排前核对捕获尺寸、上下界的权重与缩放布局，动态尺寸也要检查。已重排的权重
  不得按原始布局重用。只有 IPC 原始权重、激活截断或分块 EP 等有明确接口限制
  的场景才允许约束内部方案，必须记录证据和反例。执行异常必须暴露。
  实测区分 AITER 自选 Triton、AITER 的 ASM 或 MOE_C、绕过 AITER 的 Core 回退。
  记录查询结果、重排次数、实际调用、参考误差和变输入图重放。

### 跨模型算子接入与评审

- 接入前列出官方接口、已有公开入口和至少两个调用场景。优先复用 Core 实现与参数。
  模型只传入自身语义，Adapter 统一处理厂商包探测、接口转换、分派和回退。
  普通路径的选择器与运行时复用同一能力判断，按实际算子和每卡分片维度选路。
  注意力还要核对 Q 与 KV 各自的精度和布局、索引格式。禁止按模型名、权重名选路
  或按卡型写死 TP。各厂商 ABI 独立校验，保留真实硬件、对齐及拓扑限制。
  用满足条件的不同 TP 和同一 TP 下维度或格式不符的反例核对选路与实际调用。
- 沿用现有配置与总控。对缺包、版本接口不同、总控或单算子关闭、布局或精度不符
  验证原路径。启动计算后的异常须上报，避免静默重算。变更会影响编译时选择时，
  同步更新缓存身份。保留一个不依赖模型的接口用例和真实调用方的回归用例。
- 例如非分页 MQA 预填充统一调用
  `hcu_adapter.bridges.vllm_prefill_mqa.fp8_mqa_logits`，按
  `ops.vllm_prefill_mqa_logits` 选后端。非分页、分页、SHUFFLE 和 MX 各自验证。
  验收包括带符号输入、非零起点、空行、非单位缩放、绝对列、TopK、变长图重放、
  实际命中的包与同输入计时。区分设备算子通过和整模精度通过。
  仅将真正执行 DeepGEMM 的设备计入后端验证。其他设备验证保留原实现。
  C4 保留官方已有的原生分派，仅将 Torch 回退接到公共接口。依赖 Core
  `prefill_logits_provider` 参数的旧 LightOp 路径单独判定。
  对分页 MQA，从缓存写入方确认整页行优先键和页尾缩放，再复用
  `hcu_adapter.bridges.vllm_paged_mqa.get_paged_mqa_provider()`。
  验证默认和显式后端。总控关闭时默认 AITER、显式 AITER 和 DeepGEMM 均选
  Core Triton 接口。显式 Torch 参考路径保持不变。单算子禁用时拒绝选择。
  对照原始配置、注册结果及实际调用，禁止只测试新增的可选后端。
  不凭 shape 推测字节布局，分别验证空行、跨页、页跨度、无效列和输出所有权。
  分开记录配置选择与实际执行。DeepGEMM 成功返回才计为命中，回退需给出原因与
  接收调用的实现。Triton 接口仍可转交 Torch，不能仅凭接口名判定设备内核。
  复用 Core 分页 MQA Triton 解码时，按填充后的请求数、每请求验证行数和输出行跨度核算
  最大元素偏移。超过有符号 32 位范围时，通过公共 `paged_decode` 按完整请求分块，
  使用同一工作区的不重叠切片。覆盖临界值、跨界、MTP 尾块和多次图回放，
  不按模型、卡型或 TP 数设限，不靠缩短用户上下文绕过。
  NORMAL 布局的 MQA 预填充和分页解码分别复用 `ops.vllm_prefill_mqa_logits`
  和 `ops.vllm_paged_mqa_logits`。显式选择 `deepgemm` 后仍检查总控、单算子开关、
  设备、页布局与实际形状。保留原有默认路径，不能用 MoE 后端推断 MQA 后端。
  使用自动定长时同时覆盖完整上下文和显存收缩两种情况。对照打分宽度、页表容量和
  服务最终公布长度。分别记录预填充、分页解码的真实执行与回退原因，区分预热和请求阶段。
  对照相同输入下的短长上下文、普通解码及多步草稿回放，分卡型记录有效位置误差和耗时。
  分页 MQA 在 L1 覆盖连续页和共享大跨度页。分别核实 eager、捕获时的真实入口，
  回放要变更查询、权重、有效长度和页表，逐次对照数值，不能把回退记成 AITER 命中。
  分别测试首次命中、首次回退、异常和图捕获，禁止在捕获期间补记执行结果。
- 服务命令默认省略 `speculative-config` 中的 `moe_backend`，让 MTP 继承主干配置。
  主干指定了后端时，先核对草稿的实际权重与后端兼容性。只有需要独立选路时才写
  `"moe_backend":"auto"`，在验证记录中贴出同一权重的选择依据和对照结果。

海光加速卡统一称为 HCU。新增标识符、代码注释、测试、文档、日志、提交和 MR
使用 HCU 命名。移植时先检查旧宏和接口的实际使用处，删除无效定义。确需
保留的外部 ABI 名称须说明来源并按仓库合规流程复核，不改写外部 ABI。

Adapter 和 Plugin 后续开发都从各自最新的 `upstream/main` 建分支，经个人
fork 各提一笔面向 `main` 的 MR。区分主线开发版本和运行时目标版本。
主线 vLLM 版本从 `ci/line_card.json` 的 `targets.vllm.version` 读取。
L2 汇总和 G5 复验共用 `tools/vllm_runtime_versions.py`。缺 Core 版本、混装旧版
Plugin 或构建后缀不合法时验收失败。普通 L2 可以只安装 Core 与 Adapter，联合 G5
必须提供配套 Plugin。L1.5 按所选上游清单校验，历史复测与当前主线分开记录。
检查 L1 插件发现时另用无 Plugin 扩展的环境，避免已安装的入口影响发现结果。
保留 SGLang 的版本、镜像矩阵和主线双包互锁。检查 `vllm --version`、
`vllm serve --help` 和随包 Rust 运行程序，单独导入 Python 模块不足以验收。

联编按 [third_party/vllm](../../third_party/vllm/README.md) 操作。升级时同步审查
上游 tag、line card 和本仓库的 hcu.patch。只取官方源码，不依赖第二个仓库。
优先删除上游已覆盖的差异。审查后更新 hcu.lock.json，禁止自动刷新预期值。
先运行 python third_party/vllm/build.py --check-source 校验实际补丁与完整 Git tree。
在干净目录分别检查默认双包构建和 `--with-vllm`。用本地镜像覆盖离线取源，
另测真实远端取源。CI 先跑 `tests/adapter/test_ci_vllm_third_party.py`，
再检查目标架构和随包 Rust 版本。在隔离环境核实导入路径、设备上的
`torch.ops._C.rms_norm` 数值和 Rust 服务请求。分开报告编译覆盖与真机覆盖。
凭据由本地 Git 或 CI 注入，禁止将令牌写入 URL、补丁、日志和产物。
CI 认证仅限取源步骤。向构建进程显式传递必要变量，勿复制整个作业环境。
从工具链目录定位 HIP 头文件，缺失或多个版本时停止并核对安装。
修改构建变量清单后，以无发布凭据的本地镜像重跑完整联编，核对 DTK 的
HyHAL 库和头文件可见性。CPU 门禁无法覆盖实际的 `_C` 链接步骤。
安装前清除指向旧包的 `PYTHONPATH`，在新虚拟环境用
`python -m pip install --dry-run --no-index dist/*.whl` 核对当次产物的运行依赖。
镜像已有包保持原样，只在虚拟环境补缺包。已有版本不兼容时单列冲突，
在已匹配的隔离环境验证，不自动升级。区分服务和测试依赖，
例如 `meteorjson` 属于 `vllm-runtime`，`tblib` 用于上游测试。检查构建后 wheel 的
`Requires-Dist` 在只选择 `vllm-runtime` 时生效，再在目标环境运行
`python -I -c 'import meteorjson'`。仅用 `--no-deps` 安装不会解析 extra。
不要依赖 SGLang 镜像预装的包，也不要无条件替换 DTK 的 PyTorch 或 Triton。
独立的 `vllm-router` 由 `vllm-runtime` 安装，与 Core 自带的 `vllm-rs` 分开验收。
升级前检查 DTK 源的 wheel 元数据。构建环境无法访问 PyPI 时，用
`VLLM_ROUTER_FIND_LINKS` 构建参数指定仅含 Router 的镜像页，保留 DTK 主索引。
在原始镜像核对 Torch、Triton、Core 的版本不变，检查 `vllm-router --help`
和回环 HTTP 转发。单独验证真实 PD 链路。

### 提交前必查：启动方式与上游一致

多模态模型的示例命令、CI 和整模验证默认保留官方多模态入口，TP、DP、EP 及其组合都适用。
先核对实际权重、处理器和 Core 支持的模态。不要为节省显存或绕过启动失败默认添加
`--language-model-only`，也不要用其他参数把支持的模态配额全部置零。
仅在用户明确要求纯文本、做对照或排障时单列纯文本命令，说明原因和限制。
在同一默认图服务上分别验证文本请求和真实媒体请求（如有图像能力，检查图片内容与回答是否相符）。
MR 中分别记录命令与结果，未测或受阻的模态明确标注。文本精度不能代替多模态验收。

保留通用安装和 SGLang 的精确内核版本约束。vLLM 基础运行路径不得将 `sgl_kernel`
作为启动条件或 Adapter 版本来源。不要按架构区分这个约束。对 gfx928、gfx92a、gfx936、
gfx938 和 gfx946 都要检查缺少模块及元数据时的插件路径。普通安装保留配套包。
分别记录隔离测试、已装包测试和真机结果。专用算子的形状与硬件限制单独验证。
L1 用只安装 Core 和 Adapter 的环境复测 `test_vllm_bridge.py`。确认找不到
`sgl_kernel` 时不覆盖官方函数，并实测 BF16 `rms_norm` 输出及四参数
`fused_add_rms_norm` 的原地更新。SGLang 专用六参数兼容接口用配套包在
`tests/adapter/test_sglang_vllm_rms_norm.py` 中独立检查输出、残差和别名。
两组结果分列。不得为通过 vLLM 的 L1 临时安装配套包。
GLM-5.3 的 TP8、TP8+MTP3 和 DP8+EP8 低延时 MTP3 分开测试，分别记录命令及证据。
双节点长上下文优先对比 PP×TP 与 PP×DP+EP，保持权重、KV 格式和 MTP 宽度一致。
要求跨机 PP、机内 DP 和 EP 时，每台只应出现自身 PP 阶段，逐一核对同一 DP 的两个
PP rank 分属不同机器，以及各阶段 EP 组全部在本机。仅凭并行度和启动成功不能确认放置。
单体 IFB 沿用 Core 的 all2all 默认值，核对实际通信管理器和各节点 rank。DP 副本间不合并
单请求 KV，分别报告自动解析长度、每副本容量、真实检索长度和前缀命中。不要把配置上限、
多副本总块数或 PD 分离的吞吐结果当成单请求长文验证。
PCP+EP 使用高吞吐，并与 DP 的低延时分开。独占服务可在启动时增加 `--cudagraph-metrics`，
使用 `python -m tools.vllm_parallel_probe` 的 `--layout tp|pcp|dp|ifb` 分别验证，
核对实际通信后端和每个引擎的起草计数。PCP 仅在 Core 日志明确降级时单列 PIECEWISE，
不得把它标成 FULL 通过。单机 DP+EP 的 IFB 基准使用 `--layout ifb`，
EvalScope 对应用 `--mtp-layout ifb`。优先省略 `--all2all-backend`，仅在日志确认
`AgRsAll2AllManager` 时认定为 allgather_reducescatter。单独核对 MoE 后端。
不得用 IFB 结果替代 DeepEP 低延时或 PD 分离测试。
单机 Python 以 TP 加 EP 跑 MTP 时，EvalScope 使用 `--mtp-layout tp-ep`，
用 `--parallel-size` 指定实际 TP 组大小，`--draft-width` 指定实际草稿长度。
仅开启 TP 时保留 `--mtp-layout tp`。不要根据 MoE 模型或 EP rank 字样推断 EP
已开启。核对启动参数、引擎配置和同轮日志里的每个 TP、EP rank 与进程。
L2 验收 PP、PCP、DCP 叠加 MTP 时，用同一份服务日志核对启动参数、唯一的
EngineCore 初始化、rank 0 的实际进程组和全部 Worker 的名称与 PID。TP1 不带
`_TP0`。总卡数为 PP × PCP × TP，DCP 在 TP 内分组，EP 编号按流水线阶段独立。
不得用无关日志中的 rank 文本补缺，也不得用捕获日志代替本轮请求的图调度和接受计数。

单机 Python 的 PP 或 DCP 叠加 TP、EP 和 MTP3 时，用 EvalScope 的
`--mtp-layout pp` 或 `--mtp-layout dcp`，同时传布局轴大小和 `--tensor-parallel-size`。
PP 的总卡数等于 PP × TP，DCP 在 TP 内分组，DCP 大小必须整除 TP。
核对独立的权重路径、首个服务别名、引擎生效配置和所有 worker 分组。
TP+EP、PP、DCP 的 EvalScope 验收复用 L2 的 MTP 配置解析。并行轴、通信后端、
eager 开关和服务名只取唯一顶层字段。方法、草稿路径和宽度必须来自同一个
`SpeculativeConfig` 的直接字段。显式草稿路径与命令核对，自动选择保留 Core
解析子目录和独立权重路径的能力。用重复、嵌套和正常别名三类日志回归。
两种布局均为单个 DP 引擎，不能借用 DP 或 PCP 服务的通信记录。
复核时保留原服务日志、前后指标、`checkpoint.json`
和 `answers.json`。原始运行和 `--replay` 都要核对全部预热和正式请求的序号、
结束原因、输出长度和摘要。出现错误答案时收齐其他请求与结束指标，仍须判失败。
同一服务可以连续测多轮。每轮使用新目录，核对起始与结束日志的长度和摘要。
仅统计这两个位置之间的图调度。后续追加的日志不得改变前一轮的结果。
没有结束位置的旧记录不能用于新版回放，保留原始在线结果并重新采样。
每次采样由探针把 `before` 和 `after` 原始字节的 SHA-256 写入同一份
`answers.json` 的 `metrics_sha256`。缺失或不匹配须重新采集，不得事后补摘要。
同时对照访问日志的同轮标记、实际端口、预热与正式请求编号、前端和图表进程。
联合验收即使省略前端选项也要核验请求来源和图表 PID。覆盖彩色日志与同端口重启，
重复轮号不得重用历史标记，采集时只接受本次请求发出后新追加的访问记录。
即使模型、引擎数、输出长度一致，混用其他服务或另一轮的日志和指标也必须失败。
EvalScope 联合验收先用 `python -m tools.vllm_metric_window before --server-log "$LOG" --out "$WINDOW"`。
定宽草稿验收按下文在单机或 D 端的 `before` 增加逐位预检参数。成功后只提交该轮请求，
等图表和指标刷新后用相同服务地址、日志和窗口目录执行 `after`。保留访问日志。
下面示例的日志和指标均指工具生成的 `evalgraph.before/after`、`eval.before/after`。
普通 Mooncake 联合验收加 `--prefill-logs P_BEFORE P_AFTER`，分层 MTP 用
`--layerwise-mtp`。P 和 D 的 before 使用同一轮号，第二端用 `--round` 指定第一端
输出的轮号。各自留存独立证据，不得把一端的快照重复用于另一端。
双节点分层 MTP 在 P 端 before 加 `--rdma-side prefill --rdma-device "$P_HCA"`，
D 端加 `--rdma-side decode --rdma-device "$D_HCA"`。端口非 1 时同时指定
`--rdma-port`。after 沿用起点配置。联合验收保留 `--rdma-devices "$P_HCA" "$D_HCA"`，
由服务日志摘要核对每端本轮的原始端口计数和指标。核对两端来自不同系统启动，
同端设备、方向、端口和启动标识在本轮保持一致。独立计数文件、同机 PD 和
缺少绑定计数的历史记录仅可用普通入口单独复核。保留 D 端仅 FULL 时的严格双图失败。
只监听 IB 地址的服务，在该节点本机两次都传 `--host "$P_IP" --port "$P_PORT"`。
回环地址沿用默认值。保留 `eval.endpoint`，禁止更换端点或混写多个服务的日志。
联合验收的 Python 端使用单个 API 进程。DP 会默认启动多个进程时加
`--api-server-count 1`，不改变 DP 数。普通 Mooncake 也须逐端核对 32 个成功
聊天请求、前端及 PID。缺请求、HTTP 失败、重启、冒用 bootstrap 进程均须拒绝。
只有 curl 抓取的独立指标可供预检，不能替代联合验收的原始快照。
单个请求超时应保留其他编号、结束指标和可用日志边界，失败项只记编号和错误类型。
禁止删掉失败项后重算通过率。GSM8K 的独立观测失败与 L2 结果分开报告。
v0.36 已安装通用空批次修复时，INT8 保留类级方法查找，在包装生效和解除后都测试
三维空批次。通用修复和实例绑定共用总控、单算子开关与 Core 能力检查。关闭任一
开关或上游已支持时，禁止给实例另绑 `forward`。旧 Core 关闭修复后可能仍有
零元素推断宽度异常，须区分关闭验证与正常推理。仅在需要本地兼容且通用修复
未安装时，在 Core 定义的 Linear 类上适配空输入，保留实际
输出宽度、偏置返回约定与 TP 通信。覆盖类级 `forward` 在层构造前后
被包装及恢复的情况，包含带或不带 `functools.wraps` 的包装、继承和重复加载。
保留外部包装的调用路径，并以 `test_int8_empty_layer_contract.py` 验证。
图统计必须逐行检查模式、正整数计数和填充关系。Rust 每条记录只含一个批次，
同一 DP 的输出 rank 和进程须稳定。合法双图记录后混入一行坏数据也必须失败。
联合验收逐一比对图调度的 DP 编号与同轮有成功请求的解码引擎，允许编号不连续。
Mooncake 只取 D 端。启用 `--require-active-decode-engines` 时还要核对活跃引擎
是否全部提供调度记录。引擎总数相同不能证明编号匹配。
区分截断、空答和编号错误。缺少输出证据的旧记录须重测，不得用 HTTP 200 代替。
单机 Python 服务做 HumanEval 32 时，用同一组追加式日志和投机指标验证并行配置。
在 `python -m tools.vllm_evalscope` 后传入评测目录、模型和以下参数。TP、PCP、DP
分别选择 `tp`、`pcp`、`dp`，按实测规模填写并行度和草稿宽度。例如 PCP8 + EP8 + MTP3
使用 `--mtp-layout pcp --parallel-size 8 --draft-width 3 --graph-logs start.log end.log
--speculative-metrics start.metrics end.metrics`。这条路径自动检查服务启动、前端、32 次
请求、各引擎与草稿位置、图调度和通信后端。不得手填更低的图要求。精度门槛和思考
配置按场景预先约定。双机传输仍用 Mooncake 与两端 RDMA 证据单独验收。

双机使用官方 MooncakeConnector 的 layerwise 模式时，P 端按 PCP + EP + DeepEP HT，
D 端按 DP + EP + DeepEP LL 启动，分别保留带图指标的单次启动日志。用
`python -m tools.vllm_parallel_profile` 分端检查角色、实际通信后端、MTP 宽度、网卡和
每个 EP rank 的初始化。启动检查只覆盖配置。再走代理与直连对照，核验跨机 KV 字节、
接收端外部 token、RDMA 端口增量和失败计数。不要把单节点精度、D 端预热、分端启动或
仅有网卡流量当作双机通过。保留 DSpark 分层连接器自己的验收路径。
做长输入对照时，给 `tools.vllm_mooncake_probe` 同时传 `--receipt-repeats` 和
`--min-external-tokens`。按实际分词长度留出生成空间，核对单次代理请求与活跃 D 引擎
的外部 KV 增量。直连对照和工具验证放在 HumanEval 计分窗口外。

验证 layerwise MTP 的打包稀疏 MLA 时，P 和 D 都使用 `FLASHMLA_SPARSE` 与
`fp8_ds_mla`。分端 `tools.vllm_parallel_profile` 和联合 `tools.vllm_evalscope`
验收都加 `--require-packed-mla`。核对每端 Mooncake 注册的 Worker 身份与主干、
草稿的实际自注意力层表。Core 可能只打印一次层表。索引器、其他进程、其他轮次或
仅有启动命令都不能证明后端生效。保留独立的图覆盖结论和传输证据。

以目标版本的 `vllm serve --help=all`、配置解析代码和实际生效值为准。先跑
默认组。MR 同时提供可复制的最短服务命令和单独的测试参数。移除冗余变量、
默认卡号、默认后端和重复的草稿配置。若必须偏离官方行为，列明复现方法、
影响范围、对照结果和退出条件。缺少依据时不得把绕行参数写入默认路径。
Rust 对照组只切换 `VLLM_USE_RUST_FRONTEND=1`，核对实际前端与忽略项。
Python 和 Rust 均以本轮进程、监听端口、`/health` 成功及 `/v1/models` 返回的目标模型
共同判定就绪。不要等待特定前端的启动日志。就绪后分别记录请求、图调度和精度。
单独验证 Rust 与 Attention 的组合时，用同一权重分别测试 TRITON_ATTN 和
FLASH_ATTN 的 eager 与默认图模式。用 EngineCore 或 Worker 的语言层表确认实际
后端。视觉层、包导入和启动参数都不能代替语言层证据。区分图捕获与请求分派。

指定注意力后端或 KV 格式时，分别从 eager 和默认图的语言层表核实生效值。
包含视觉层、GDN、QSA 索引或草稿的模型要区分主 KV 与辅助缓存。主干必须有
符合要求的自注意力记录。显式 FP8 需有主干 KV 标签，显式冲突必须失败。
Core 全局只打印一次的层表无需每个 rank 重复。保留请求正确、实际层错误的反例。

用 `tests/manifests/vllm_qwen_mtp_v036.json` 区分具体权重、架构与解析器。
新增手动 L2 用例时只在清单标记 `manual_l2: true`，并检查工作流的设备和版本门禁。
纯 TP AITER 和 EP 分开验证。按 `aiter_experts` 查同一次启动、同一个 Worker 的主干和
草稿层数、类型及精度，不能以 CLI 代替实际层表。保留 W4A8 主干配 INT8 草稿的组合。
内部解法交给本机 AITER 查询，是否调用该解法由设备测试确认。FP8 权重只在 gfx938 验证。
Qwen4、Qwen3.8 的本轮容量对照要求 `--max-num-seqs 64` 或更大。
分开记录调度上限、成功请求数和实测并发。前缀组单独加
`--prefix-match-unit 64 --enable-mamba-shared-prefix-checkpoint`，用不同后缀、
冷缓存和命中增量验证块内复用。另测 `--use-replayssm` 与 MTP3。
扩展前缀检查只比较同一长输入的热缓存、独立冷缓存和重放输出，逐个核对全部 8 个
token。失败时查看 `first_mismatch_1based`，不得仅凭命中量或热缓存重放一致判通过。
先查 PLE 层和实际权重，再测 Engram。用 CPU 权重位置、跨进程同一映射与
ETP 分片分别证明卸载、同机 DP 共享和跨 DP 分片。KV 卸载优先验证
Mooncake Store 的写入和回读。图文、思考、流式和非流式工具调用分别留证。

Mooncake 分层 MTP 的精度窗口，两端分别核验 32 条聊天请求、RDMA worker 与图分派。
按[分层 MTP 的双节点评测](../../docs/frameworks/vllm-ci-gates.md#分层-mtp-的双节点评测)
对齐传输、活跃引擎和逐位置验证与接受计数。分开记录角色命中、完整图覆盖与精度。
D 端满命中外部 KV 后可能只调度 FULL，禁止补入其他窗口的 PIECEWISE 或改写期望模式。
默认就地验日志，MR 只记录汇总、命令和失败边界。

将空闲节点上的单机对照、跨机 PP、Mooncake PD 和 CPU 单测分组并行。
大模型按相同权重、硬件、上下文和请求负载分别验收单机、跨机 PP 和 PD。
运行前逐节点核对每卡总显存和可用显存，不从架构或产品名推断容量。当前 gfx938
优先按每卡 96 GiB 验收。更大显存、混合容量和软件限额的结果单列。遇到 OOM，
以首个致命异常和分配栈区分权重加载、工作区预热、图捕获与 KV 分配，记录尝试
分配量和剩余显存。不要把分配器可恢复的重试告警当作最终失败原因。
核对配置与权重索引摘要，版本不同的结果单列。按架构归档命令，每项标明前端、
并行策略与实测上下文。投机方法按官方模型配置选择，检查实际接受量。
PD 优先通过 vLLM Router 验证。长输入短输出记录输入吞吐和首 token 延时，
短输入长输出记录每个输出 token 的延时和 P95。区分端到端与引擎侧指标。

在独占的空闲服务上单独运行
`python -m tools.vllm_prefix_probe --model "$MODEL" --port "$PORT" --shared-prefix-tokens "$N"`。
选择匹配粒度的整数倍并覆盖多个缓存块。先查本轮 Core 的缓存组大小与
`kv lcm block sizes`，结合生效的命中对齐粒度选取整块边界。混合缓存中单个
`block_size` 可能小于调度边界。若 Core 的 `num_hash_lookahead_tokens` 大于零，
为探针加 `--hash-lookahead-tokens "$L"`，L 取实际生效的前瞻长度，不能直接用草稿数。
块后的 L 个 token 也参与缓存键，换尾必须从这些 token 之后开始。预算至少为
N + L + 1 个输入和八个输出 token，换尾与重放仍各要求命中 N 个 token。
探针语料不足时补齐分词后的输入，禁止缩短预期命中长度来通过验收。
按冷启动、换尾、同长度异前缀、换盐、原盐重放
核对命中增量和相同输入的输出 token。PD 另查两端各引擎的本地命中和外部 KV，
禁止用传输字节替代本地命中。探针和性能测试均在精度窗口之外执行。

启动前复查授权卡的占用，给每组独立端口、日志和退出清理。跨机 PP 必须核实
两个节点的 rank 和实际输入长度，区分单卡、单机多卡与多机。容量对照保持每卡
显存预算一致，记录 `--max-model-len -1` 的实际解析值和通过的最长请求。
PD 和 Store 共用首行随机五位数提示。要求纯数字，保留格式错误的原始结果，
不得剥除 Markdown 后判为通过。PD 同时检查直连答案、外部 KV、传输量和错误计数。

gfx938 的可扩展 KV 回归要覆盖 TP1 和 TP2。使用带线性注意力的权重，
先保持默认显存参数和分块上限，实发超过一个预填充分块的请求，再做显式预算对照。
记录图预热后的 Torch 上限、KV 容量、HTTP 状态、结束原因及答案。
仅健康检查通过或 `/v1/models` 返回完整上下文长度不能证明预填充可用。
显存预算按通信初始化后各 rank 的可用物理显存判断。驱动版本仅用于记录，
禁止按驱动版本、固定 DTK 路径、模型名或 TP 数量选择预算。gfx938 可扩展 KV
自动预算最多使用空闲显存的 95%，外部 IPC 权重只扣一次。已有更低预算时保留。
总开关关闭、显式显存比例或 KV 字节数均保留 Core 预算。分配器按实时状态和
用户配置判断。覆盖 TP1、TP2+EP、TP4、不同显存容量和非线性注意力模型，
用 `--max-model-len -1`、默认图和 MTP3 核对提交 KV 后的长请求和缓存容量。

对 `--max-model-len -1`，用 `tools.vllm_model_suite` 的 `context-limit` 核对
每个进程图捕获后的实际长度。独立复核用 `python -m tools.vllm_context_limit`，
传入服务别名和有效上限 L。正例须逐个核对 L−1 个输入 ID 和 1 个输出的用量，
负例须确认为超限 1 个 token。将预期的 400 请求放在计分窗口之外。
各组单独保留服务身份、自动调整日志和上限证据，禁止跨前端或模式借用结果。
启动与报告复核须将本轮 EngineCore 的最终容量决策与 `/v1/models` 返回的长度逐项核对。
可扩展 KV 的预热前估算不能代替最终值。记录的服务上限与实际发送过的最长请求分别报告。

扩展上下文时，先核对 `/v1/models` 的有效长度，再用独占服务运行
`python -m tools.vllm_long_context`。详见 `docs/frameworks/vllm-ci-gates.md`。
用服务的模型 ID 和 `/tokenize` 校准，不能假定本地存在同名路径或 `tokenizer.json`。
长文默认检查每条回复的思考内容。只有预先指定的非思考组可用 `--no-thinking`。
遇到截断空答，保留默认组，再用长文探针的 `--thinking-token-budget` 向 Core
传递请求级预算。对照时固定题目、输入长度和生成上限。逐条核对思考用量和最终答案，
不得用预算组替代默认组，或从思考原文中提取答案计分。
分开报告精确取码、思考、前缀隔离、图调度和每个草稿位置的接受数。短回复未覆盖
所有草稿位置时保留联合失败，不得借用其他请求的命中数或事后移除检查。
长文取码失败时按请求记录 `answer_status`，区分错码、正确数字夹带文本、空答和其他格式。
超时先核对 `error_stage`。区分聊天请求与前后两次指标读取，不能把超时算作错码，
也不能用引擎累计生成数推算单条未完成请求的思考用量。
同题在前缀命中与独立缓存盐下表现不同时，核对逐层后端、实际输入与命中长度、
预填充分块和图调度。先用同一逻辑 KV 对照冷请求末块与命中后缀的逐行注意力，
覆盖非二次幂 GQA 分组、部分尾页和非连续页表。算子通过仍须保留整模失败记录，
不得单凭命中计数推断缓存或精度格式是根因。
不保存回复原文。只有精确命中且正常停止才通过。旧记录只有布尔结果时不得推断失败原因。
按部署计划预先确定验收模式，默认要求 FULL_AND_PIECEWISE。只验收解码图时，
在长文探针显式传 `--expected-graph-mode FULL_DECODE_ONLY`。不能在失败后按
日志降档。仅计本次请求的调度，排除 Python 首张可能跨窗口的缓冲表。
混合 KV 以各 rank 热身后的实际长度和请求用量为准，不能按单一块长推算。
同时给出实际输入、生成上限、实际生成、停止原因、精确检索、换题和换盐命中数。
保留首次换题零命中，检查后续不同问题能否复用共享前缀。区分同题重放、
共享前缀和独立冷请求。按同一窗口核对双图、前端和可选 MTP，单独说明显存
分配重试。长输入、长输出与 HumanEval 独立报告，禁止把请求预算写成实测长度。

常规组保留上游 Prefix Cache 默认值。用独占服务执行
`python -m tools.vllm_prefix_probe --model "$MODEL"`，对同一引擎依次发冷请求、
原样重放和独立盐值的冷请求。两次冷请求命中须为零，热请求须有正增量，
三次输出 token ID 完全一致。按引擎核对查询量，拒绝指标缺失或被其他请求污染。
共享前缀专项再加 `--extend-prompt`，先写入较短提示，再对追加文本做同盐、
换盐和原盐重放。只比较三次追加文本的输出，单独记录 `prefix-extension`。
指定 `--prefix-match-unit` 并启用共享检查点时，追加
`--sweep-match-unit`（值同服务端）专项，单独记录 `prefix-boundaries`。
同一次分词、同一段完整输入，用相邻两个命中边界分别测试。核对两组独立冷请求
以及每组热请求和重放的输出 ID。保留首个差异位置，禁止挑选通过的分块上限代替默认组。
共享检查点专项还要执行 `--sweep-suffix-unit`，取服务端的匹配粒度。记录
`prefix-suffixes`，固定两处命中边界，从 1 到一个匹配单元逐个验证剩余长度。
用实际回显和命中计数确认每档确实覆盖，不能用重复截短输入代替更长的后缀。
按档比较独立冷请求摘要，原长输入还须与文本追加和边界探针一致。普通服务不加这些探针参数。
当后缀输出有差异时，独占同一服务，另跑 `--sweep-origins-unit 64`（按实际匹配粒度调整）。
每档换盐重复两轮。每轮分别用短提示续算、完整输入冷算建立缓存，再以相同命中长度
重放两份完整输入。核对五次请求的命中数、两种重放之间和各自相对建缓存请求的首个差异，
以及逐路径的跨轮差异。任何一项不符保留失败，诊断结果不能替代原来的后缀验收。
对照 GDN 预填充时只给对照组加 `--additional-config '{"gdn_prefill_backend":"triton"}'`，
核对 Worker 实际算子及解码路径。仅凭启动时的 Triton/FLA 提示不能证明子算子选用了 Triton。
配对时核验实际输入和独立冷输出的组合摘要 `cold_reference_sha256`。即使两边
各自重放通过，输入或输出不同也要保留失败。图模式和 Python、Rust 两套对照均适用。
复核历史报告时按探针类型重算请求数、命中范围、相邻边界和预热长度。命中数只接受整数，
拒绝用三请求记录替代四请求追加记录。即使摘要和 PASS 标签相同，也要拒绝含首个差异位置的记录。
同一服务内也要核对文本追加与按 token 提交的完整输入。不要把服务别名、盐值或
热请求命中数混入摘要。旧报告缺少证据时重新采集。只保存合成探针的摘要和计数。
块内复用还须核对命中数和物理块长。官方全注意力管理器只登记提示尾部的
可复用部分块，不能假定任意共同前缀都命中最后一个 64-token 边界。
追加对照通过不能证明任意分叉位置复用，也不能证明跨批次逐位一致。

先在独立环境[复现 CPU 作业](../../docs/frameworks/vllm-ci-gates.md#在本地复现-cpu-作业)。
检查 Node.js 和测试子进程实际导入的 Adapter 路径。保留 LightOp INT8 模拟测试的
CPU 分类。安装包验证另用服务环境，分别记录源码和 wheel 的结果。
多笔 MR 修改同一文件时，分别测独立分支和实际合并树。核对合并树中的退出检查、
显存预留和前缀门禁都在，禁止按整个文件覆盖不同分支。记录各分支提交和运行包来源。

升级时先保留 [双卡默认 G5](../../docs/frameworks/vllm-ci-gates.md#双卡默认图模式与-eager-的逐-token-对照)
两份独立报告。手动运行 `vllm-g5-gfx936`，覆盖 W8A8、E5M2、FLASH_ATTN 和
TRITON_ATTN。再运行 `vllm-g5-gfx938`，覆盖 BF16、E4M3、FLASHMLA、EP、MTP3
和 Python、Rust。两台机器有空闲卡时并行跑两个架构。只要有一项缺失或失败，
就保留未通过状态。每次用新目录，逐项核对服务名、引擎版本、注意力层清单、
实际 FULL 和 PIECEWISE 调度，以及原始和重放回执。普通 PR 检查通过不能替代这两项。
记录 `runtime.observed_config` 的编译策略，和实际执行的层后端分别报告。
复核 `summary.json` 的 `graph_policies`。逐模型、逐次启动核对
`compilation_backend`、`compilation_mode`、`ir_enable_torch_wrap`、
`custom_ops` 和 `ir_op_priority`。vLLM 0.36 切换编译后端时可同时改变
算子选择和 IR 包装。做归因实验时固定其余配置，并核对两次启动日志。
字段缺失或日志冲突时保留未知，不能补默认值。图执行证据和精度判定仍需独立核对。
MTP 短请求在预热后与 G2–G4 结束时各采一次空闲指标。短测允许末位接受数为零，
但必须有各位置的验证计数，按差值核对固定宽度、接受前缀和总数。G5 和 PP 报告
复核这两组计数，不能补造旧报告缺失的验证次数。长窗口的 EvalScope 和并行验收
仍须每个草稿位置有实际接受。不要把短测通过写成每一位都已接受。

所有 `--compare-graphs` 对照都要核对 `probe_graph_window`，包括未采集 logprobs 的任务。
G5 要求同一服务和原始两条短请求的窗口分别有 FULL 与 PIECEWISE 调度。用原始日志字节
区间和摘要复算窗口。Python 在边界等待统计刷新，Rust 只认输出 rank 的逐批记录。
预热、后续重放、另一前端和另一端点的调度均不得补齐窗口。双卡 G5 专项还需按回执
逐长度核对预填充次数和实际补齐档位。两条同长请求只报合计。
`--compare-frontends` 检查前端功能。要验证每个前端的图执行，分别使用
`--compare-graphs --graph-frontend python` 和 `--compare-graphs --graph-frontend rust`，
使用独立输出目录，保持同一清单、权重、并行配置及默认图模式。清单锁定前端时不得覆盖。
单个 DP 引擎的 Rust 图统计还需核对 `dp=0` 和最后一个 PP 阶段的输出 rank。
按照 Core 的 `world_size - tp * pcp` 计算。多 DP 评测仍逐引擎绑定，不套用单引擎编号。
普通夜测也要按清单核对所有模型的必选门禁和两次启动的设备分配。
模型需要采样、工具或前缀检查时，缺任意一项都应失败。不得仅凭四个通用门禁放行。
若机器有交还时限，按历史启动及清理耗时安排最后一组，预留退出时间。
交还前复查本次任务的进程树和卡占用，不因 SSH 观察超时重启作业或中断他人任务。
L2 每次启动真实服务前都要复查本次使用的物理卡，包括 eager 后的默认图和切换前端时。
正常结束、就绪超时和请求异常都先只向本次服务主进程发 SIGTERM。
保留最初的失败原因，单独核对 `shutdown` 的退出码、耗时、内部强杀、泄漏和设备故障。
服务提前退出也要检查日志。清理成功不能抹掉原始错误，清理失败也不能替换原始错误。
操作员取消任务时保留快速回收本次进程组的路径。
CI 使用官方 VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS，
未指定时给 90 秒清理 worker 和 EngineCore，外层最多等 150 秒。保持官方请求排空配置。
验证 HCU 0.36 的 `vllm serve` 默认值时，另开不注入 CI 变量的 Python 与 Rust 服务。
核对默认请求策略下的 90 秒清理上限、显式覆盖、总控关闭与正数 `--shutdown-timeout`。
以引擎回收日志和实际耗时分别取证。区分请求排空、Python GC 和 HIP 动态库析构。
升级时复核 Core 的 `get_engine_process_shutdown_timeout` 和官方默认值，再决定是否保留覆盖。
记录退出码、耗时和内部强杀。主进程返回 0 仍要检查 worker、EngineCore、Rust 前端
和剩余进程组。Core 0.36 的 Process manager 管理引擎进程，Subprocess manager
单独管理 Rust 前端。两种强制清理日志都要判失败，不能以父进程返回码代替。
发生升级信号、超时或非零退出时判失败。取消和超时只回收本次进程组。复核显存独立执行。
排查时用同模型对照 Rust 和 Python，分别记录前端、worker、EngineCore、主进程和显存。
禁止用固定 sleep、提前强杀、跳过析构或只检查显存空闲来代替退出检查。
遇到 Triton nanobind 引用告警时保留原始 stderr。用独立解释器对照仅导入、JIT、
编译和退出前的 GC 冻结状态。按进程核对告警来源，并分别记录进程退出与显存回收。
不得通过过滤日志或修改全局 GC 策略消除告警。
对 v0.36 的服务退出单独检查 Triton IR 引用。对照仅导入、清理后重新冻结、
退出回调解冻三组，保留 stderr。覆盖服务与离线 V1 EngineCore，回调仅在解释器
退出时对已加载的 Triton 和非空冻结堆生效。
单独检查 `vllm bench serve` 客户端的 stderr。隐藏 HIP 和 CUDA 设备后，客户端
可能既不加载 EngineCore 也不激活运行时插件。用真实 CLI 参数验证引导阶段只注册
一次退出清理，保留 HCU、0.36 版本和总开关合法性检查。Core 在总控关闭时仍会冻结
Triton 引用，退出清理独立于算子选型。分别用总控开关两种状态检查退出，禁止为客户端
初始化设备或改动服务端超时。用独立进程对照解冻前后，再用无插桩命令验收。
离线同步 PP 在子进程完整退出后
判定日志和逐 token 结果，任何退出升级、nanobind 泄漏或设备故障都不能发布通过证据。
在 CPU 清单和实际 pytest 结果中核实退出测试未被宿主筛选跳过。
实测 Python 和 Rust 前端，分别记录主进程耗时、内部强杀、
显存和引用告警。升级时复核上游 API 生命周期和 EngineCore 是否仍会冻结堆。
可选多媒体依赖先用当前解释器查父包，再检查子模块和实际解码。区分未安装、
解释器路径不一致和动态库错误，禁止仅为消除探测告警替换镜像内的 Torch。
两套镜像都通过 `hcu-runtime-aux` 安装 torchvision、torchaudio 和 torchcodec。
检查 wheel 的依赖标记并在构建所用的 DTK 归档中一起解析 Adapter 与 aux。
单独下载未指定版本的包会绕开 Adapter 的 Torch 约束。用实际解码器读音频和视频，
单独检查 `decode_image` 是否存在。不要把导入成功当作所有媒体接口都可用。
复查不能替代调度器的独占分配。只对有效的忙卡读数间隔一秒复查，最多重试 15 次。
读数无效或查询失败立即报错。持续占用时保留失败记录，等空闲后重跑同一组对照。
启动后若发生显存争用，先核对进程归属，再判断是否为模型容量问题。
在 L2 清单指定 `expected_weight_format=bf16` 时，稠密模型与 KV 测试共用
`dense_bf16_weight_count` 读取分片头。保留真实投影和未量化证据。
MoE 必须有专家权重，不得因缺少专家而删除格式声明或退回稠密检查。
当 W4A8 的分片同时出现打包 INT4 和 INT8 专家时，按配置中的主干深度、MTP
层数和专家数量检查分片头。只允许在追加的草稿层或独立的 `mtp.layers` 中使用
INT8 专家。逐层核对 gate、up、down 投影及其缩放，打包权重还要核对形状字段。
保留缺失、重复、越界、主干混入 INT8 及 FP8 的反例。CI 只判定存储格式，
CT 规则仍由 Core 和 Plugin 解析。预检通过后须独立验证服务启动及 MTP 接受情况。
区分 CT 文件的打包单位和后端的矩阵对齐。对逐通道 INT4 转原生 INT8 的路径，
按 TP 切分后的两个 K 维验证每个 INT32 包含 8 个码值。额外保留本地宽度 128、
64 的回归。使用专用打包布局的调用方仍须验证 H 为 512、I 为 256 的倍数。
先跑省略 MoE 参数的服务，再与显式 AITER 对照，保留各自的实际后端和判题结果。
单独复测官方 `VLLM_BATCH_INVARIANT=1` 时，保留未开启的对照组。
先按实际层类型核对上游准入。v0.36.0 的 `qwen_gdn_linear_attn.py` 在 GDN 层
拒绝批次不变与推测解码或 ReplaySSM 的组合。还须单独核对初始化 KV 时的
逐层能力检查。该版 `QwenGDNAttentionBackend.supports_batch_invariance()`
要求 `current_platform.is_cuda()`，HCU 上即使关闭 MTP 仍会被拒绝。
本地 FA 的批次不变开关不覆盖 GDN。普通 MTP3 图配对保留原参数，
另在不带推测解码和 ReplaySSM 的相同配置上分别开关批次不变并记录启动结果。
禁止用移除 MTP 的结果替代原组合，禁止在适配层绕过 Core 的检查。
升级时重新核对这一限制。G5 失败时从 `token_differences` 取相同前缀下的
首次分叉，比较两个被选 token 在两侧的分数，保留同分及候选缺失的证据。
同分也不能放宽 G5。所有支持的 HCU
按实际共享内存限额复测官方持久矩阵乘，分开记录 BF16、FP16、FP32、转置及连续权重、
不同批量的公共前缀和改变输入后的图重放。保留官方调优结果和 K 归约顺序。
分别测总控开启和 `VLLM_HCU_USE_CUSTOM_OPS=0`。后者仍需保护官方 Triton
GEMM 的共享内存上限。64 KiB 设备上的默认 BF16、FP16 三阶段配置可能申请
80 KiB 或更多。仅调整未调优的 128×128 三阶段配置。BF16 和 FP16 的 K=64
分块降到两阶段。FP32 的 K=32 分块在 gfx936 两阶段仍需 96 KiB，降到一阶段。
保留官方 N=1 窄分块。总控关闭时不启用可选 HCU 算子或自动打开 FA。
保留 `HCU_DISABLE_OPS=vllm_batch_invariant` 的显式禁用。先在稠密模型上
确认 worker 初始化、推理及退出，再检查混合模型的后端准入，分别报告结果。
共享内存等设备常量查询不能在注册时初始化设备，也不能把返回整数的原生算子
放进 Dynamo 图。用返回整数的测试算子跑 `torch.compile(fullgraph=True)`，
在 backend 捕获实际 FX 图，确认至少捕获一张并逐图排除该算子及其默认重载。
再用同一 wheel 分开测真实服务的 eager 与默认图。仅比较数值不能证明算子在图外。
独立内核数值测试不能替代整机启动、默认图和 G5。不可把此诊断开关加到日常服务命令。
本地 FlashAttention 启动时读取 `FA_BATCH_INVARIANCE_ENABLE`，普通服务和性能基线保持未设置。
两个默认 G5 任务从 `ci/vllm_extended.sh` 启动时清除继承的两个批次不变开关。
不要在通用服务入口或独立诊断中清除用户选择。编译后端设为 eager 的图执行
仍需核对 FULL 和 PIECEWISE，不能作为默认 Inductor 或纯 eager 的验收结果。
仅在明确要求批次不变时，由 Adapter 在首次间接导入 FA 之前按官方
`VLLM_BATCH_INVARIANT=1` 补齐该开关。尊重显式 0、总控及
`HCU_DISABLE_OPS=vllm_batch_invariant`，禁止修改已加载模块。
遇到 Core 明确拒绝批次不变模式的注意力层时保留原始限制，不能用稠密模型的结果代替。
通过 Plugin 核验实际生效值，并在新进程中逐字节对照单请求、混合批次与换输入图重放。
模型端先在已预检且只可见两张空闲卡的环境里分别运行以下命令，MODEL 指向本地权重目录。

```bash
VLLM_BATCH_INVARIANT=1 python -m tools.vllm_batch_probe "$MODEL" --tensor-parallel-size 2 --out batch-graph.json
VLLM_BATCH_INVARIANT=1 python -m tools.vllm_batch_probe "$MODEL" --tensor-parallel-size 2 --enforce-eager --out batch-eager.json
```

探针按卡型解析 FP8 KV，BF16 模型可另用 `--kv-cache-dtype auto` 做对照。
每次只在同一进程内比较单请求、三条混批、四条换序混批和单请求复测。
核对所有 TP rank 实际共同解码以及每步 token ID、前五个候选和返回的 logprob。
探针禁用前缀缓存并限制并发为 8，仅用于诊断。保留独立的默认图 G5 和普通服务基线。
同题答案波动时，在独立计分窗口外运行 `python -m tools.vllm_chat_replay`。
固定请求模板、思考设置和输出上限，比较串行与并发请求。记录所有超时、重复回执、
首个分歧位置和答案摘要。HTTP 并发不能证明同一步解码。禁止将重放结果替换到原始判题报告。
禁止把单一执行模式的混批一致外推为 eager 与图模式逐位一致。
同版本 Plugin 可能有多次构建。对照 `g5.json` 中的 `plugin_python` 及交付包摘要，
用 `paired/plugin-python.json` 追查文件差异。不同摘要的验证结果分开保留。
单独调整 rms_norm 或 fused_add_rms_norm 时仅配合 `--compare-graphs --probe-logprobs`，
诊断结果单列。禁止依靠修改全局默认或加模型特例掩盖原始差异。

每次升级 vLLM 时，Daily 镜像版本和仓库只从 `ci/line_card.json` 中的
`targets.vllm` 读取，注册中心取 `HARBOR_SITE`。通过
`python3 -ISB ci/vllm_runtime_check.py --image` 生成完整三段版本的发布标签。
禁止把某次的完整镜像、日期、版本、摘要或机器本地缓存写成工作流默认值。
与 Plugin 同步核查发布版本和仓库。跨卡验证时记录当轮不可变摘要，
升级后重新解析，并用模拟的新版本测试选镜像逻辑。验证镜像中的 Core 版本和
导入来源，现有依赖匹配时不重复安装。解析或校验失败时不得自动改用旧镜像。

手动 G5 选用已包含两条入口和配套工作流的 ref，`pr-number` 仅指定待测合并提交。
构建和 G5 共用镜像，L0 独立运行。用受信镜像摘要固定 `HCU_VLLM_CI_IMAGE`，记录
对应的 Plugin 提交，确认 DTK 构建环境、无卡构建的 `AMDGPU_TARGETS` 和 wheel 共享目录。
跨平台传源码时用 `git -c core.autocrlf=false archive --format=tar.gz -o source.tgz HEAD`，
在目标端核对归档摘要。Bash 脚本及构建时由 sed 读取的 `sgl_kernel/version.py`
须保留 LF，避免脚本解析失败或版本号读取为空。
发布前按实际要求核对每个 HIP 编译单元。使用 CPU 运行
`python tools/vllm_wheel_targets.py --targets "$AMDGPU_TARGETS" "$WHEEL_DIR"/{sgl_kernel,vllm}-*.whl`。
不要依据日志里的编译参数或 `on_gfx950` 等宿主函数名认定覆盖了某张卡。
DTK 26.10 默认 DCC 17 拒绝 gfx946 时，核对 AI LLVM 22 和对应设备库。
每份发布记录分开标注二进制覆盖、真实卡型和数值测试。
两类 runner 将模型挂载到统一的 `HCU_VLLM_MODEL_ROOT` 下。L1.5、L2、Preload、
并行、数值和观测任务共用该变量，单次诊断仅在命令内调整路径。服务命令保留原生参数。
夜测汇总和通知都须从 PP3 的原始 token 重新计算结果，拒绝缺失、错误深度和浮点 ID。
图对照先跑默认 `--compare-graphs`，再用新目录和
`--compilation-config '{"backend":"eager"}'` 定位编译差异。核对引擎日志中
的 backend、实际 FULL 和 PIECEWISE 次数及完整补全。编译诊断即使通过
也不能替代默认 G5 或覆盖第一次失败。
短补全探针只接受一条索引为 0 的非空结果，核对结束原因及实际 token 数。
四个 token 的探针若以 `length` 结束，必须用满四个 token。逐字比较整段输出，
包括运算结果后的换行与标点。这个规则只适用于短探针，不能放宽正式问答的截断检查。

若 BF16 模型逐 token 首次分歧处多个候选同分，保留原请求并额外检查
`logprobs=5`。用 `--compare-graphs --hf-overrides '{"head_dtype":"float32"}'`
复测同一组请求，保证两端使用同一个输出头设置。与编译后端对照分开执行。
记录实际 KV、图执行次数和完整补全。仅数值 worker 的投影探针能直接证明
logits 类型，服务参数回显只能证明请求过该设置。

用 `--compare-graphs --probe-logprobs` 复测逐字分歧。两臂先各自执行原始探针，
图侧固定调度统计后再独立重发 `logprobs=5`。重发文本必须与原响应完全相同，
候选或分数缺失时只判诊断失败，不能把它当作同分的证据。首个不同 token 与
首个不同字符分别编号，保留原 G5。

在启动前给每个图对照分配一组独立的 eager 和图服务别名，保存在两份报告的
`graph_services`。对照时核对两端的别名、角色、模型路径、设备和命令。端口可变，
允许预期的图捕获和编译诊断差异。不能混用不同轮次、注意力后端、KV 精度或容量、
加载方式和最大长度。缺少配对记录的旧报告只能用于排查，需要重跑才能通过新版 G5。
逐项核对 `probe_receipts.original` 和 `probe_receipts.replay`。每次响应必须
属于本次启动的服务别名，提示顺序、结束原因以及输入、输出、总 token 数
必须与原始请求一致。两端的服务别名可以不同，提示和输入 token 数必须相同。
不要混用新旧报告。即使拼接后文本一致，逐 token 分词不同也应判定 G5 失败。
图调度汇总覆盖整段请求，不能单凭它断言某一次短提示命中了哪张图。
分别报告 HumanEval 题分和正式请求窗口的图覆盖，列出目标模式、FULL / PIECEWISE /
NONE 调度次数和 `graphs.coverage_issues`。NONE 表示该批没有走图。双图只命中一种时，
先查 `worker_adjustments`，再对照批次 token 数与捕获档位。没有后端调整记录时，
只能说明本轮缺少覆盖。独立短提示复测、预热和历史满分均不能补算正式窗口。
单模式检查单列，缺少独立窗口标记为未记录。不得为通过检查而事后更改目标模式。

夜测 L2 仅在图对照分支开启上述回放。查看每个模型的 `result.json` 和
`summary.json` 的 `top5_diagnostics`。只在两端模型配置和设备一致时，
逐条提示对比相同前缀的候选，包括第一次选词不同的那一步。其后各步以及
较长回答的多余部分计入 `excluded_steps`。`exact_steps` 表示所选 token、
分数与五个候选的分数完全一致的步数，分母是 `compared_steps`。
另查 `candidate_set_changes` 与共同候选的最大绝对对数概率差，
`max_delta_at` 中的提示与 token 下标从 0 开始。缺少共同候选时不补零。
逐字通过仍可能存在概率漂移。对照算子改动时同时复测相同设备的吞吐，
保留原包与实验配置各自的分数、图调度和延迟，再决定是否修改默认路由。

隔离预填充补齐时可另加
`--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,5,6,7,8,16,24,32]}'`，
核对引擎生效配置和实际 PIECEWISE 输入行数、补齐行数。该对照不修改解码捕获，
也不将某道题的长度写入日常服务默认值。
单 DP、固定推测宽度的短探针对每条 PIECEWISE 记录检查实际档位。
从引擎记录取不小于输入长度的最小预填充尺寸，缺档、越界或跳档均失败。
例如 5 个 token 遇到 `[1,2,4,8]` 应补到 8，有 5 这个档位时就用 5。
FULL 使用独立的解码尺寸。多 DP 同步补齐、动态推测与 PD 窗口需按各自调度方式验证。

测量 W8A8 的算子影响时，每个前端先跑默认组，再把以下参数单独或一起加到
`tools.vllm_model_suite --compare-graphs --probe-logprobs`。eager 和图组使用相同设置。
诊断写入独立的 `diag-*` 子目录。核对引擎日志里的 IR 优先级与自定义算子列表。
确认实际执行的内核还需设备跟踪，不能根据配置或短文本相同就修改全局默认值。

```bash
--kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c"],"fused_add_rms_norm":["vllm_c"]}}'
--compilation-config '{"custom_ops":["+silu_and_mul"]}'
```

在 gfx936 复核 vLLM 0.36 的自动选择时，移除上面两项诊断参数。使用 BF16 计算、
SiLU、对称逐通道 INT8 权重和逐 token 动态 INT8 激活，指定 E5M2，分别跑
FLASH_ATTN 和 TRITON_ATTN。TRITON_ATTN、后端留空和 MLA 应保留上游算子选择。
仅对 FLASH_ATTN 核对图侧两项 RMS 的首选为 `vllm_c`，`custom_ops` 包含 `+silu_and_mul`。
分别与显式配置对照。检查相同设备两种顺序下的预热后吞吐。
不要据此改动其他架构、量化格式、批次不变开关、编译后端或捕获范围。

普通单机 EP 用例省略 `--all2all-backend`，检查 HCU 上 Core 将 `auto` 解析为
`allgather_reducescatter`，核实主模型实际通信实现。计算后端独立核实。
打包 W4A8 的 DeepGEMM 验证保留 `--moe-backend deep_gemm`，不能从通信
参数推断走了 AITER。把 DeepEP 专项和 Mooncake P 高吞吐、D 低延时单独记录。

单机 IFB 在专用空闲服务上执行 `python -m tools.vllm_ifb_probe --model "$MODEL" --dp 8`。
按部署实际 DP 数调整参数。用同一 rank 的长请求流和短请求检查重叠，短请求答对后
长流必须仍有有效输出。两次指标采集须覆盖全部引擎，只有目标 rank 增加一次 stop
和一次 length。其他流量、计数器重置或串行完成均需排查。单独核验图回放和专家布局，
请求重叠不证明 HT、LL 选择，也不能代替 PD 分离测试。

要单独判断 RoPE 的影响，保留相同的 RMS 设置，把第二项替换为
`--compilation-config '{"custom_ops":["+silu_and_mul","+rotary_embedding"]}'`。
在同一卡型和同一权重上对照只开 SiLU 的结果。记录首个分歧 token 和两侧
top-5 的分数，即使两个候选分数相同，也不跳过 G5 的逐 token 一致性检查。

要在同一算子配置下检查短预填充的影响，可将第二项替换为
`--compilation-config '{"custom_ops":["+silu_and_mul","+rotary_embedding"],"prefill_cudagraph_capture_token_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]}'`。
也可去掉 RoPE 或省略 RMS。两组核对相同的算子请求和对应的 IR 优先级，
只有图组传入并核对预填充档位。结果保存在 `diag-*-prefill-sizes` 下的
`eager` 和 `graph-prefill-sizes` 两组目录。更换档位时另选 `--out`，保留默认 G5。

测试官方交互模式时，先单独运行 `--compare-graphs --probe-logprobs --performance-mode interactivity`，
再用同一档位加上上述 RMS、SiLU 和 RoPE 参数。两轮分别写入 `diag-interactivity`
和 `diag-rms-vllm-c-silu-rope-interactivity`。不要混用显式预填充列表、编译后端或输出头设置。
每轮的 eager 和图组都要核对 Core 的 `Performance mode set to 'interactivity'.` 日志。
图组记录引擎初始化时解析出的预填充档位，忽略启动参数中未解析的 `None`。
保留默认组及单独开启交互模式的结果，各组均按原 G5 门槛核对短答和实际双图调度。

当 Core 明确记录 PCP 与完整图不兼容时，核对实际 PCP 参数和同一服务的
`graphs.pcp_restriction`。Python 和 Rust 均用原始调度表独立核对 PIECEWISE。
此字段通过时双图 G5 仍失败。Hy4.1 Flash 的 DFly7 仍需实际调度两种图。
在 Hy4.1 Flash W4A8 和 W8A8 的独立 HumanEval 32 题窗口保留默认捕获档位。
使用已校验的上游 DFly 回移，先完成工具探针，空闲后截取图日志和指标。
Python 用 Uvicorn 访问记录，Rust 用同一进程的 `access_log.rs` 响应记录。
窗口内应恰有 32 条成功的 chat 请求。预热、算术和工具调用放在窗口外。
Rust 的 worker 调度表只证明图执行，不能用批次数代替 HTTP 请求数。
W4A8 和 W8A8 各自保留 Python、Rust 两个独立窗口。即使模型别名相同，也应分别
校验启动日志、HTTP 来源和图调度。在截取窗口前保留服务启动到预热完成的完整日志。
Python 默认 Uvicorn 访问行没有 PID，用启动 PID 对照 Core 图表。Rust 核对
前端 PID 及各引擎的输出 worker。截断、换进程、拼接其他服务的图表均不能通过。
给 `python -m tools.vllm_evalscope` 增加以下参数。Rust 测试将 `python` 换成 `rust`。
此参数只用于评测验收，服务启动不加额外环境变量。

```bash
--graph-logs "$WINDOW/evalgraph.before" "$WINDOW/evalgraph.after" --expected-graph-mode FULL_AND_PIECEWISE --verify-chat-window \
--expected-frontend python --speculative-metrics "$WINDOW/eval.before" "$WINDOW/eval.after" --draft-width 7 \
--expected-decode-engines 1 --require-active-decode-engines --require-all-draft-positions --minimum-passed 32
```

TP8+EP 单副本只有一个解码引擎。按 DP 副本数填写引擎数，不能用卡数代替。
评分窗口内 FULL 和 PIECEWISE 的实际调度次数都必须大于零。保留 NONE 的次数。
按引擎核对每位验证数与草稿轮数、接受数与总数，再检查七个位置都有实际接受。
短请求只证明算子路径可用，不能代替评分窗口。该选项仅用于有逐位指标的定宽草稿验收。

Hy4.1 Flash 的 TP8+EP、DFly7 验收需再检查完整矩阵。仅矩阵采样时，使用
`<清单别名前缀>-<python或rust>-<本轮目录名>` 作为唯一的 `--served-model-name`。
例如 `w4-python=hy1325` 用 `hy41-w4-python-hy1325`。EvalScope 的 `--model`
同名。每轮换新目录，启动参数、计分结果和两个指标快照需指向同一别名。
旧的共用别名只能用于诊断。将 `EVAL_ROOT` 指向四个独立 EvalScope
结果目录的父目录，`LOG_ROOT` 指向同名日志目录的父目录。每个日志目录内保留
`evalgraph.before`、`evalgraph.after`、`eval.before` 和 `eval.after`。
在 Adapter 根目录执行下列命令，等号右侧换为本轮四个不同的目录名。

```bash
python -B -m tools.vllm_evalscope_matrix \
  --manifest tests/manifests/vllm_hy41_dfly7_v036.json \
  --eval-root "$EVAL_ROOT" --log-root "$LOG_ROOT" \
  --run w4-python=hy1325 --run w4-rust=hy1320 \
  --run w8-python=hy1326 --run w8-rust=hy1323 >hy41-matrix.json
```

CI 只在退出码为 0 时收录该轮。四组均须通过原始窗口复核，实际调度 FULL 和
PIECEWISE，且每组均达到 32/32。权重路径、TP8+EP、上游回移版本和工具探针
仍需由启动记录独立确认。其他定宽草稿模型使用单独的清单，沿用双前端验收入口。

Rust 前端首次生成前可能只暴露总数。先用真实生成预热各解码引擎，等服务空闲，
再用正式 `before` 快照检查模型、引擎、空闲状态和逐位指标，无需单独抓取 `/metrics`。
以下以单引擎 DFly7 为例。MTP3 改用 `--draft-width 3`，多引擎预检和评分都加
`--expected-decode-engines` 并填写实际引擎数。P 端、非草稿评测和 `after` 均省略预检参数。

```bash
python -m tools.vllm_metric_window before --port "$PORT" --server-log "$LOG" --out "$WINDOW" \
  --model "$SERVED_MODEL" --draft-width 7
# 仅在上一步成功后提交本轮 32 题，等服务空闲、图表和指标刷新。
python -m tools.vllm_metric_window after --port "$PORT" --server-log "$LOG" --out "$WINDOW"
```

逐位计数齐全时允许零基线。缺失时禁止补零，须重新预热并用新轮号取样，P/D 两端同步重取。
预检失败不会保存起始快照或端点文件。预检不计入精度或接受率，评分仍须核验逐位增量。
Rust 的 `--enable-auto-tool-choice`
若被上游明确忽略就省略，仍须检查实际结构化工具返回。双图探针用
`--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker` 记录调度。
Rust DEBUG 下同一请求可出现两条 tower-http 跟踪和一条访问记录。仅用
`access_log.rs` 的 INFO 响应计数和划定窗口，核对前端 PID、轮次、指标摘要和实际
Worker 调度。兼容 Core 的短文件名和完整模块路径，重复或畸形访问记录仍须拒绝。

验证 gfx928 总控关闭时，用 BF16 分别核对 TritonExperts、TRITON_ATTN 和 TRITON_MLA。
MLA 解码与预填充单独记录，解码使用 Triton 时预填充仍可使用本地 FlashAttention。
仅 gfx928 的 vLLM 0.36 在总控关闭、无官方可用稀疏后端时使用 BoltOps Triton。
沿用 `FLASHMLA_SPARSE` 和 Core 的自动选择，保留单算子禁用，限定 BF16 查询与
BF16 KV。其他架构、总控开启和显式其他后端均不切换。不能把稠密 `TRITON_MLA`
或 XPU 参考核当作 HCU 稀疏后端。用 `tests/vendor/test_flashmla_prefill.py -k boltops_sparse_mla_replay`
区分直接调用、Core BF16 方法绑定和实际服务。前两项检查数值、LSE 和换输入回放，
不能证明后端已注册、支持打包 FP8 KV 或支持 QSA。整模必须另查进程实际调用及缓存
格式。核对当前 Triton 版本的调优配置，回退默认值时不得宣称调优性能。

五架构 FP8 KV 单卡手动任务使用 `vllm-kv-gfx928`、`vllm-kv-gfx92a`、
`vllm-kv-gfx936`、`vllm-kv-gfx938` 和 `vllm-kv-gfx946`。仓库变量
`HCU_VLLM_KV_RUNNERS` 可将完整任务名映射到已配置的单卡 runner 标签。
未配置时沿用原单卡 runner，任务会核对真实设备。权重根目录须含 BF16
`Qwen3-8B`。用 `HCU_GPU_IDS=0 HCU_VLLM_MODEL_ROOT=/models OUTPUT_DIR=results/kv-gfx938 bash ci/vllm_extended.sh vllm-kv-gfx938`
在独占的对应卡上执行。此处只向 CI 分配设备。错卡不能冒充实测，缺证据不能通过。
两臂仅请求 `fp8`，核对解析后的格式、引擎生效值、实际图调度、自动长度和逐字一致性。
单卡 KV 与双卡 G5 共用引擎初始化记录校验。每臂核对唯一的 Core 初始化行，
将模型路径、服务别名、实际 TP 和 `enforce_eager` 与该臂的预期逐项比较。
工作流汇总时重新从预期目录读取 BF16 权重分片头并核对数量。
单卡同质 KV 验收按检查点的文本层数，分别验证 eager 和默认图的精确层号覆盖、
每行数量与来源。不得合并不同进程的局部表，或将此规则套用到混合注意力和 PP 分片。
回归要保留启动参数不变，分别篡改引擎日志、报告计数、权重类型以及删除分片。

遇到短文本门禁失败，先查 `finish_reason` 与 `completion_tokens`。
若为 `length`，保留原预算失败结果，固定服务参数只改变请求预算做对照。
不得将截断算通过，不能仅因其他模型改善就改动默认输出头。验证报告不保存思考过程。

权重和 KV 格式分别验收。`q3-w8a8-kv8` 的 `expected_weight_format=w8a8`
检查 compressed-tensors 的单组通道 INT8 权重、动态逐 token INT8 激活及逐层配对的
BF16 缩放张量。除 `lm_head` 外，`ignore` 中的模块名必须与分片头中保留
BF16 的投影逐项匹配。缺失、重复、额外排除或出现打包权重均拒绝。
混合 W4A8 不使用该约束。KV 仍按设备解析为 E5M2 或 E4M3。

同步 PP 升级时先用 `python -m tools.vllm_pp_relay --pp 2 --out relay.json`
核对独立请求、混合批次和分块预填充的 40 个 token。夜测必须另按 `--pp 3`
的实际深度验收，单请求可能在混合批次通过时仍有错位。再按相同权重与 KV 格式
比较默认调度和 `--no-async-scheduling` 下的 PP2+MTP3。保留默认服务参数。
若看到 `num_scheduled_tokens_np >= num_logits` 断言，先检查草稿与采样
token 到达的先后顺序，再查通信超时。禁止通过关闭图或把整条流水线串行化过关。
升级 Core 时先复查上游 #52179 和 #72920，原生调度通过以上回归后移除
0.36 的 SyncPPScheduler。自定义调度器、异步和总开关关闭时保留原行为。

合入前单独验证 L2 时，手动选择 `pr-hcu-test.yml` 的 `lane=vllm-l2` 并填 PR 号。
从 PR 合并树构建 wheel，沿用夜测的模型清单和图对照。逐模型核对 eager 和默认图
两份原始结果、实际图调度与 logprobs，缺任一项判失败。不得用单模型 observe、
L1.5 或 main 的另一轮夜测代替 PR 的 L2。新增入口需先存在于调度分支的受信任工作流。

L1.5 的 PR 标签和默认手动任务保留单卡。完整复测时在 `pr-hcu-test.yml` 手动选择
`lane=vllm` 或 `lane=all`，填写 `pr-number` 并勾选 `full-vllm-upstream`。留空 PR 号则
验证所选分支。沿用 PR 的 L0、提交、源码树及本轮构建 wheel 校验，只有夜测下载夜测产物。
完整复测和夜测均用 `tools.vllm_upstream_matrix` 在四张已分配的卡上并行跑两个单卡分片
和独立的 `facebook/opt-125m` TP2 preload。按清单核对每个节点、回退开关、上游提交和
运行环境。单组 observe 返回 0 也可能有失败，完整矩阵按汇总的 verdict 判定。
分片预检失败时，汇总必须保留分片名和原始错误。缺少上游提交或运行环境记录仍判失败，避免缺字段异常覆盖预检原因。
使用调度器分配的物理卡号。只对 TP2 preload 进程组按两卡 PCI 拓扑选择容器允许的
本地 CPU。核对 summary.json 的 preload_cpu_affinity，inherit 表示沿用原绑定。
超时时在同一机器、同一对卡、相同分片数上对照，分别检查三个用例的 JUnit。
不要把实机 CPU 编号、taskset 或测试环境变量带入用户的 vllm serve 命令。
每次使用新输出目录。并行启动服务时分开保存端口、PID、服务日志和评测结果，
用各自日志的起止快照统计图执行次数。MoE 对照还要确认实际路由的层数和实现。

L2 对比 eager 和默认图时先看 `graphs.dispatches`，再看 `probe_differences`。
空数组表示两条补全逐字相同，null 表示证据不完整。差异位置 `first_diff_char`
从 0 开始按原文字符计算。首个数字相同也不能忽略后续差异。固定权重和 KV 格式，
分别去掉 PP、MTP 或只改注意力后端，保留每轮完整结果。双机正式窗口只走 FULL
时单独复测 D 端短输入，不把直连结果计入双机调度。TP2 preload 超时先区分
子进程清理和父进程退出，保留上游超时值和原始失败，绑核对照独立报告。
原生 `vllm preload` 升级时先确认 Core 仍用 spawn。协调进程不执行线性算子，
避免为它引入 LightOp 的 HIP 注册和退出开销。就绪后检查实际加载权重的进程
仍按原配置注册算子，覆盖命令行和 `python -m` 入口。分别核对各 rank 退出、
父进程退出码和显存回落。禁止通过关闭总开关或强退父进程满足退出时限。
若 TP2 preload 在 serving 或 unresponsive-sibling 阶段报 `AF_UNIX path too long`，
核对 CI 的 TMPDIR 字节长度。只为上游权重缓存测试创建私有短路径别名，保留
原暂存盘和设备绑定。复跑 startup、serving、unresponsive-sibling 三项，检查
JUnit、summary.json 和测试进程退出。不能仅以 observe 作业的退出码判断结果。

空批次线性层先探测 Core 的 apply_flattened。已能处理零 token 时保留原实现。核对二维、三维、非连续和预量化输入，检查输出宽度、单次调用及异常传播。诊断时用总开关或 HCU_DISABLE_OPS=vllm_empty_linear 单独关闭，正常启动不添加开关。容器重启后重新检查内存盘、模型索引与实际导入版本，跨节点先核对权重版本。

自动工具调用先按模型推荐采样验证流式和非流式。检查 `tool_call_count` 和
`matching_call_count`，单次调用场景要求两者都为 1。重复调用保留失败记录，
单独对照请求参数 `parallel_tool_calls=false` 和温度 0，每次只改变一个条件。
不要把这些诊断选项写进默认服务命令。只记录计数，不保存或执行返回的工具参数。

用 `run_case` 临时增加诊断参数时显式传入 `_command_builder`，仅替换模块中的
`server_argv` 不会改变已绑定的默认值。核对报告的 `command` 和实际进程日志，
包括解码图模式及算子优先级。参数未生效的对照必须作废重跑。贪心输出遇到候选
同分时留存首个分歧位置的 logprobs，不改比较规则，也不凭优先级认定内核已执行。

检查当前权重的模型说明和 `generation_config.json`。二者可能有不同的采样设置。
通用思考模式下，Qwen3.6-27B 和 35B-A3B 的 `presence_penalty` 推荐值分别为
0 和 1.5。在请求中用 `--presence-penalty` 单独做对照，不修改服务全局默认值。
如果 tokenizer 把每个工具调用的起始符编码为一个独立 token，可用
`--tool-start-token-id` 核对原始生成次数和解析后的调用次数。先从当前权重
确认 ID。只在返回 token 数和完成用量相等时读取 `generated_tool_starts`。
该字段为空表示证据不足，不能算作零次调用。保留相同的种子、工具模式和图配置。
在 `vllm_pp_mtp_v036.json` 的 `tool_probe` 中声明采样参数、解析器和起始标记。
每次升级复查权重对应的模型说明。四卡 PP2 任务要求 eager 和默认图模式分别返回
普通及流式两份证据，不允许用总控关闭或禁用并行调用后的结果代替。

按 vLLM 的 L1、L1.5、L2 清单和实际调用路径安排补测。仓库级 CPU 跳过清单
覆盖多个框架，先将节点映射到 vLLM 用例。仅被 SGLang 调用的用例单独归档，
不为消除这些跳过项安装依赖或占用 vLLM 的卡。共享算子从 vLLM 入口复现。
原始厂商接口、适配后接口和整模分别报告。重叠用例按节点去重。

实机报告分别记录测试脚本提交、安装包版本和实际导入路径。L1 校验来源失败时，
先核对安装包与源码内容，在独立目录按预期路径加载，再运行全量分片和汇总。
换卡型或更换安装包后，保留旧结果的版本和设备信息，单独列出尚未复测项。

默认扫描若报索引不一致，先核对来源和分片头。按 `docs/frameworks/vllm-ci-gates.md`
导出独立索引。同片 `.scale` 旧名与 `.weight_scale_inv` 实名逐一匹配用 `scale-index`。
张量名和分片集合均相同、仅分片归属或载荷字节数过期用 `header-index`。缺项、
重复或截断立即停止，禁止改原件。两端都用严格复检后的路径启动。区分 D 端纯解码
窗口和直连预填充窗口，分别验图。

双机先在 P、D 各运行 `python -S -m tools.vllm_pd_checkpoint scan "$MODEL" --full --workers 8`，
分别保存 JSON，再运行 `python -S -m tools.vllm_pd_checkpoint compare p.json d.json`。
共享盘带宽紧张时减小并发，默认单线程。两轮都要读完，保持逐文件摘要稳定，
并核对首次解析配置的原始字节。只扫头部时不能宣称权重内容一致。

HumanEval 按独占窗口采集。预热、直连和工具请求结束，等指标刷新并确认空闲后
再取快照。端口复用时先核验本轮进程、启动日志及服务名，然后检查健康端点。
直连 Python API 的图评测保留访问日志并传 `--verify-chat-window`，要求窗口内
恰好有 32 次成功的 chat 请求。额外探针或缺失请求会阻断图验收，逐题评分仍保留。
计数只能检查数量和状态码，仍须排除并发的其他流量。无访问日志的链路另验传输计数。
评测前保存 before。32 题结束再等空闲保存 after。单服务用 `--speculative-metrics D0 D1`，
双机用 `--mooncake-metrics P0 P1 D0 D1`，明确传 `--model` 的服务名和
`--expected-decode-engines`（DP8 为 8），按配方填写 `--draft-width` 和双机的
`--transfers-per-task`。拒绝缺失引擎、混合服务名、计数回退和非空闲窗口。
推测计数增量仅证明该窗口执行了推测解码。独立记录每题精度和图调度结果。
验收全部 DP 引擎时，同时传 `--expected-decode-engines N` 和
`--require-active-decode-engines`。每个引擎在本窗口内都要有新增外部 KV
（Mooncake）和新增草稿（指定草稿宽度时）。检查输出的 `decode_activity`。
单请求探针仅检查引擎集合和端到端传输。全引擎覆盖留给并发评测。
Mooncake Store 的两引擎内存回读、双节点 RDMA KV 传输、SSD 卸载分别举证。
模型套件中的 MTP 用例以实际 `--served-model-name` 取指标，预热结束后取基线，
只统计 G2 至 G4 的差值，随后才运行采样和图探针。PP 与 TP 的多个 rank 共用
一个引擎时，独立核对 PP rank 和每个草稿位置的接受数。
在 HCU MR CI (K8s) 手动选择 `vllm-pp-mtp-bf16`、`vllm-pp-mtp-w4a8`、
`vllm-pp-mtp-slimquant` 或仅限 gfx938 的 `vllm-pp-mtp-fp8`。每项可追加
`-rust`，如 `vllm-pp-mtp-w4a8-rust`。两次启动都核对日志中实际前端、
量化配置与 safetensors 专家权重存储。分别记录权重、计算精度和 KV 格式，
禁止用 BF16 计算类型推断权重。四卡清单为 `tests/manifests/vllm_pp_mtp_v036.json`，
要求同权重、同设备的 eager 与默认图两次独立启动。默认图窗口中 FULL 和
PIECEWISE 均要有实际调度。Rust 默认图使用 CI 的 GraphDispatchWorker 并检查
`source=worker_dispatch`，Python 使用 API 统计表。两种来源禁止混计，eager 不注入观测器。
独立执行 `python -m tools.vllm_model_suite` 时同样检查 Rust worker 能加载观测器。
测试器仅为带此扩展的子进程补充模块路径。日常服务无需设置 PYTHONPATH。
普通启动示例省略 `--cudagraph-metrics` 和 `--worker-extension-cls`，保留默认图。
逐批调度行仅用于 CI 图验收。可提供单独的日志阅读版，验收必须读取原始日志。
按日期、实际安装版本和进程区分运行记录，单独报告精度和退出结果。
退出码为 0 但有 nanobind 泄漏告警时，退出验收仍失败。
仅当挂载位置不同于 L2 默认值时设置 Actions
变量 `HCU_VLLM_MODEL_ROOT`。不要为普通 PR 标签自动申请四卡资源。

双机短探针和 EvalScope 都显式传 `--expected-decode-engines 8` 来检查 DP8。
在 D 端窗口两头原样保存同一 HCA 端口的 `counters/port_rcv_data`，随
`--mooncake-metrics` 传入 `--rdma-rx-counters RX_BEFORE RX_AFTER`。新双机任务也要采集 P 端
`port_xmit_data`，传入 `--rdma-tx-counters TX_BEFORE TX_AFTER`。同一评测窗口
保留四份独立快照，核对 `rdma_tx` 与 `rdma`。程序将每个计数单位换为 4 字节，核验增量至少覆盖传输量。端口总流量只能用来交叉
核对，必须同时查本次服务的 Mooncake 成功次数、外部 KV 命中和错误计数。

用安装 PyYAML 的解释器执行 `python -m tools.vllm_evalscope`，不加 `-S`。
跨卡型 L2 清单用 `kv_cache_dtype: fp8`，从实际可见设备解析后核对引擎日志。
gfx928、gfx936 用 E5M2，gfx92a、gfx938、gfx946 用 E4M3。显式格式不匹配
或多 rank 卡型不一致时启动前失败。FP8 权重仍限 gfx938，单独检查 fp8_ds_mla。
报告同时写出模型、卡型、权重精度、实际 KV 格式和是否经过启动。
跨架构回归选 `q3-fp8`，固定格式诊断必须标为 `explicit_only` 并点名执行。
工作流汇总用预留卡号和独立的架构精度表，重读 eager 与默认图各自的原始报告、
启动命令和日志，核对上下文边界、图调度与汇总是否一致。固定同一 KV 格式的
测试须逐行检查语言主干，不能用部分层的标签代表全部层。显式跳层、视觉、
混合注意力及草稿层按各自的配置验收。
检查每份新增清单的默认选择、工作流预留卡、命令、引擎日志和 summary.json 的
placements。禁止比较不同设备分配或 KV 格式下的前端和图模式。
所有 L2 分支均保留 TP 和 EP，按清单逐端核对，不依赖是否开启 AITER 专家清单。
多卡 MTP 也要在普通 TP、TP+EP 下核对 Core 参数、进程组和实际 Worker，不能只看接受率。
双机正式窗口与短探针分开。按 `graphs.batches` 区分实际和补齐 token 数。
使用配套 Plugin 时，DeepSeek V4.1 Flash 生产端先测
`vllm serve "$MODEL" -pcp 8 --enable-expert-parallel --enable-layer-split --enforce-eager`，
另加传输和推测参数。P、D 都不预设 `VLLM_HCU_DSV41_PCP_ATTENTION` 或
`HCU_VLLM_PCP_IMPL`。仅在显式回退或旧包对照时指定。普通 PCP 和 D 端不加
`--enable-layer-split`。测试总控关闭和显式 stock 时，分层缓存配置必须拒绝启动。
每个进程单独保存日志。Core 只统计同一 API 进程的模式声明和对应的连续调度表，
不能拼接 P 和 D 的日志，也不能把后续其他表格的同形行计入。对照修改前的单机
双图、双机单图和后端降级日志，分别核对调度次数及判定。Rust 走独立的 worker 记录。
即使只看到 DSpark5 的 6 token FULL 解码，也不能用直连预填充补齐评测窗口。
两端退出后检查进程、显存和 nanobind 告警，退出码为零时也要保留告警来源。

Adapter CPU 的制品包含原始 JUnit、跳过清单和检出版本。复测前核对 tree 和
模型环境，按 `docs/frameworks/vllm-ci-gates.md` 使用
`python -m tools.cpu_contracts skips` 对照补测 XML。每条记录保留参数化身份，
跨架构和不同 Core 多次通过同一测试只计一次。CI 总数可能包含子测试，
按主用例核对时单列计数。跳过、未选、失败和设备缺失分别记录。

Rust 前端先用官方参数。遇到 `--cudagraph-metrics` 只记录捕获、没有调度表时，
保留本轮缺证结论。在 Adapter 源码可导入的环境另开诊断服务，增加
`--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker`。每个 DP 引擎
仅取输出 rank 对应的 Core 批次统计。先在就绪后保存日志，再发请求，结束后保存
同一份日志的完整副本，用 `--graph-logs BEFORE AFTER` 比较。拒绝混入两路计数。
该扩展逐批记录，只用于观测调度模式，不能代表底层图回放次数或吞吐基准。
上游前端能直接输出调度表时去掉扩展。

在评测前指定 HumanEval 的题集和通过门槛。宿主机的 `tools.vllm_evalscope_isolated`
和报告验收共用 `tools.vllm_humaneval_tasks` 的题号定义。单独部署时一并复制该模块。
隔离判题仅接收一次 `--limit`，省略时使用 32。重复题、越界题必须在启动该题的
判题容器前拒绝。缺题或错误的回执不能作为一次完整评测。公共验收入口 `tools.vllm_evalscope` 和
`tools.vllm_evalscope_matrix` 默认核对前 32 题。扩展到前 64 题时，数据集、EvalScope
的 `--limit 64` 与验收的 `--task-count 64` 必须一致。检查编号 0–63 的完整独立窗口，
不能把挑选的失败题或不同轮次的成绩拼进去。双前端矩阵的每个窗口均须全对。
按任务数核对 HTTP、P/D 请求计数和各自的传输次数。并发数与总题数分开设置。

思考耗尽输出空间时保留原轮。在 EvalScope 的 `extra_body` 单独设置官方
`thinking_token_budget`，在 `--expected-generation` 顶层核对同一整数。
不能把它放入 `chat_template_kwargs`。即使只对照部分生成参数，也要按实际记录
的预算检查每题的思考用量。按题分别检查思考内容、计量、正文、
停止原因和执行正确性。限制思考后仍要验证输出格式，不以预算合规替代精度。
分开记录 EvalScope 原始 `passed` 与正常结束且正文非空的 `complete_passed`。
逐题复核 `incomplete_passes`，保留判对但输出不完整的原始记录。截断或空正文
仍会使整轮验收失败，不用这两种计数的差值推断截断总数。

vLLM 的手动 CI 和 nightly 均用 `ci/vllm_extended.sh vllm-numerics` 运行
`--bf16-switch`。核对模型和输出头均为 BF16，关闭组作基线，开启和默认组
分别核对全部 24 个贪心 token 与共同前缀的 Top20 最大 logprob 差值（不超过 0.15）。
三组在采集和复核时都逐位置检查 Top20 概率和。允许尾部概率，
超过 `1 + 1e-5` 则拒绝该证据，即使三组完全相同。
保留每组算子调度与独立 LightOp 命中证据。开关一致性不能替代 L2 模型精度。
CPU FP32 仅供显式独立诊断，不纳入 vLLM CI。禁止用历史报告、显式后端或
输出头覆盖替代默认 BF16 验收。SGLang 的精度检查保持独立。

双机 Mooncake 在隔离窗口内先用随机回执核对代理和独立缓存的直连结果。
对总是先思考的模型，用 `tools/vllm_mooncake_probe.py --max-tokens 2048`
同时给两条路径留出生成空间。只返回思考文本仍判失败。长上下文再用相同和
不同的 cache_salt 对照，分别报告本地命中、外部 KV token 与发送字节。
例如 gfx936 的 Qwen3.6 MTP3 对 8,033 token 的输入可复用 7 个 1,088 token
页，仍传输 416 token。混合注意力的发送字节降幅不能由 token 数直接推算。
固定每题传输数只适用于无缓存命中且分片组数稳定的独立评测窗口。

双机 8+8 的 PCP8/DP8、EP8、DSpark5 回归使用 `vllm-pd-evidence.yml`。
P 端按层划分、eager、DeepEP 高吞吐，D 端 DeepEP 低延时，两端使用 DeepGEMM。
先结束直连、代理和工具探针，再采集同一窗口的 32 条 EvalScope、两端 RDMA、
图调度及每个解码引擎的外部 KV 与投机计数。每端记录宿主机标识摘要、实卡数量、
部署版本和权重校验，PD 报告用 SHA256 绑定 EvalScope 原文件。将一对
`*-PD*.json` 和 `EvalScope-*.json` 放入同仓运行产物 `vllm-mooncake-pd` 的根目录。
手动或复用工作流时独立传入 run_id、arch、adapter_sha、plugin_sha、
core_version、tools_sha。部署与采集工具的提交号分别填完整 40 位。
正式 32 题的每个解码引擎都要有外部 KV、草稿和至少一次实际接受，且各引擎
计数之和与汇总相符。单请求探针允许零接受。历史记录只能按历史口径回看。

双端节点摘要取自各自采集记录，至少包含实际 command、node_id、device_count、
runtime、权重校验，P 端还需 source_owners 和 swa_owners。节点标识取自宿主机。
节点记录含 `architecture` 或 `adapter_tools` 时，打包和离线验收都要逐端核对
外部指定的卡型与采集提交。按 D 直连、代理顺序提供两份独立工具回执。
两份都要通过结构和参数检查，以 `tool_calls` 结束，调用数和匹配数均为整数 1。
用新目录打包，再将该目录内的两个 JSON
作为同一个产物上传。严格验收失败时保留证据和失败状态。采集服务仅接受能解析的
完整参数与已登记的官方短参数，禁止外部配置文件、未登记的缩写或假权重。

```bash
python -m tools.vllm_pd_bundle --prefill p.json --decode d.json \
  --direct receipt.json --tools direct-tool.json proxy-tool.json \
  --evalscope "$EVAL" --arch "$ARCH" --model "$CHECKPOINT_NAME" \
  --hca "$P_HCA" "$D_HCA" --ports "$P_PORT" "$D_PORT" \
  --adapter "$RUNTIME_ADAPTER" --plugin "$RUNTIME_PLUGIN" \
  --core "$VLLM_VERSION" --adapter-tools "$TOOLS_COMMIT" \
  --expected-graph-mode FULL_AND_PIECEWISE --out "$NEW_BUNDLE"
```

已归档的原始报告可直接复核。

```bash
python -m ci.vllm_pd_report "$PD" "$EVAL" --arch "$ARCH" \
  --adapter "$RUNTIME_ADAPTER" --plugin "$RUNTIME_PLUGIN" \
  --core "$VLLM_VERSION" --adapter-tools "$TOOLS_COMMIT"
```

默认要求评测窗口同时调度 FULL 和 PIECEWISE。仅受控组加 `--capture-tokens 12`。
有明确后端限制才独立跑 `--expected-graph-mode PIECEWISE`，不能代替双图组。
历史报告仅可本地加 `--historical` 核查，退出码 2，不能计入本次通过数。

工具调用分开验收冷缓存、复用前缀、auto、required 和具名选择。探针用
`--host` 直连 P，用每条请求独立的 `--cache-salt` 排除缓存命中。
先按模型的采样设置运行，再保留贪心对照。MiniMax M2.5 用
`--temperature 1 --top-p 0.95 --top-k 40`。即使参数正确，正文出现 JSON
也不能代替结构化 tool_calls。记录调用是否成功，不保存模型思考文本。

模型 L2 遇到强制思考的模板，先检查模型模板与前端日志。用清单的
`reasoning_parser` 选择官方解析器，在 Python 和 Rust 核对独立的思考字段，
只对最终答案做严格判定。GLM-5.3-Flash 使用 `glm47`。不要用字符串截断、
包含正确数字或禁用思考来绕过 G3。保留原始失败状态，报告不保存思考文本。
对需要思考的 L2 用例，从预热到 G4 使用同一组请求设置。先检查是否在正文前
耗尽输出预算。必要时在清单指定 `chat_max_tokens`，不改变服务上下文和判分规则。
L2 对 `finish_reason=length` 分别记录 reasoning 和 content 的状态，不保留截断文本。
`repeated_tail` 表示末尾 2048 个字符以同一周期精确重复，至少含四个完整周期。
预热返回 `finish_reason=length` 时保留 warmup 失败，总结果不得通过。服务仍存活时，
在预热后重新读取 MTP 基线，继续独立的生成、短答、长输入和工具检查，保留正常退出证据。
请求超时或连接中断不能视为请求已完成。不要通过提高预算、关闭思考或替换后端覆盖原始失败。
覆盖 1–512 个字符的周期，包括整段重复。没有命中也不代表不存在更长或近似的循环。
先固定同一输入、种子和输出预算，对照 eager、默认图、KV 精度与后端，
再单独验证采样或预算。重复提示仅供定位，截断仍判失败。
非流式思考请求的预算大于默认 128 时，L2 客户端的读取超时为 600 秒，其他请求
保留 120 秒。区分客户端超时、生成截断和服务启动失败。出现超时时保留失败记录，
按相同权重、卡号、提示、采样、思考预算和图模式复测，不能用延长等待掩盖错误回答。
Qwen3-0.6B 的 PP2 和 Rust TRITON_ATTN 使用
`qwen3` 和 2048，原始 128 仅够部分请求。按 `result.json` 的 `chat_options`
核对对照组。算式、含解释的文本和截断的正确数字都不能通过只允许数字的题目。

组合并行优先对照同一权重的 eager 和默认图模式。核对 Core 的 PP 配置、
每个流水线阶段的进程以及 MTP 各位置计数。多轴进程名如 `Worker_PP1_TP0_EP0`
包含 TP 与 EP 后缀。只见一个阶段时不能用排布参数推断另一阶段存在。
普通 MTP、组合并行和 AITER 专家清单共用 Core 启动配置解析。只认顶层唯一的
`speculative_config`，方法和草稿宽度必须来自同一配置。用嵌套和重复字段做反例。
对 HumanEval 的前后快照做差，另存短输入探针窗口。探针测到两类图时，
仍要单列评测窗口实际使用的图模式。
在 gfx938 上用 `tests/manifests/vllm_pp_mtp_v036.json`，对 BF16 和 Channel FP8
分别运行 `tools.vllm_model_suite` 的 `--compare-graphs`。每组预留四张卡，
启动前核对根目录、text_config 的量化声明和实际分片头，包括权重索引引用的子目录。
gfx936 禁止加载 FP8 权重，不能由目录名或 BF16 计算精度推断权重精度。INT4/INT8
模型可在已验证的稀疏 MLA 配置下使用 `fp8_ds_mla` KV。不得将该缓存选项当作 FP8
权重放行条件。GLM5Next NoPE D512 在 gfx936 上使用 TP8、关闭 MTP，并核对 Kpool。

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
EvalScope 1.16 的 `status=success` 只表示评分完成。逐题对齐预测、样本、评分和
`execution_result` 的题号，核对执行结果、布尔 `passed`、`acc` 和汇总分。
按 EvalScope 的 `ChatMessage.text` 规则用换行拼接最终文本，逐字核对
`score.prediction`，避免同题号的其他轮次替换当前判分。
分别记录判题超时、代码测试失败和生成达到上限，不在报告中复制异常正文或模型回答。
图模式对照出现分差时，先核查同题的结束原因和提取结果。保留两轮独立成绩，
不能凭一轮采样差异认定算子错误或修改默认图策略。
即使返回 stop 或达到分数阈值，缺失最终文本也必须阻断。按同一模型、同一采样参数
分别测试 DCP+EP、TP+EP+MTP3 和 DCP+EP+MTP3，不能用对照组代替组合的精度。
对 DCP+EP+MTP 出现的空答案，保留默认图模式和默认调度结果，再单独加
`--no-async-scheduling` 重跑相同的 32 题。记录逐题差异和实际草稿接受数，
用另一随机种子复核。不改变其他拓扑的调度默认值，不能把同步对照标成异步通过。
在 0.36 的 TRITON_MLA 和 BF16 FLASHMLA 上，异步 MTP 验证不能把包含被拒草稿的 CPU 长度上界
当作实际历史长度。先用设备端真实长度计算每个验证 token 能看见的 KV，再按
DCP 分片。覆盖不同查询宽度、空分片、混合预填充、图回放以及总控关闭的对照。
分别核对实际分派、空答案、截断和草稿接受量。单算子图回放不能代替整模 FULL。
由实际 KV 组的 builder 向 Core 声明解码宽度。同步调度或总控关闭时，
分片 DCP 的 MTP 仅声明单 token 支持。不要在平台层按后端名称改写图模式。
FULL 重放须验证同一捕获档位从两条真实请求切到一条加补齐，以及跨档位切换。
检查块表、本地长度、全局长度、查询起点的地址和内容，补齐行不得残留历史长度。
BF16 FLASHMLA 要分别验证默认并发上限和较小档位。分片 MTP 展开的行数可能
超过请求数。DTK 的单次调度按最多 512 行分组，每组独立保存调度状态并跨层复用，
整批共享 KV。对 1,024 行进行换输入回放，核对输出与 LSE 顺序。保留原始图捕获
档位，不能仅凭调整 `--max-num-seqs` 后启动成功就关闭缺陷。
FP8 的 dense FLASHMLA 要单独核对 DTK 调度器的行数限制。gfx938 实测
`get_mla_decoding_metadata_dense_fp8` 可接受 4095 行，4096 行会触发原生断言。
保护范围包括构造器预分配和 MTP 展开后的实际调度。每次最多 2048 行，
各片独立刷新 tile 和 splits，查询、块表和长度同步分片，整批共享 KV。
核对 4096、2052、1024 行的发射大小分别为 [2048, 2048]、[2048, 4]、[1024]。
在 gfx938 E4M3 和 gfx936 E5M2 各跑下列换输入回放，按 FP32 参考核对输出和 LSE。

```bash
python -m pytest -q tests/adapter/test_vllm_flashmla.py::test_dense_fp8_flashmla_mtp_graph_refreshes_split_rows
```

BF16 的结果不外推到 FP8 KV。PCP 若只执行 PIECEWISE，单独报告官方路径的
精度，保留严格 G5 失败。Hy4.1 Flash 的 DFly7 仍要求 FULL 和 PIECEWISE 都有实际调度。

```bash
python -m tools.vllm_model_suite dcp2-ep-mtp3 dcp2-ep-mtp3-flashmla --manifest tests/manifests/vllm_hcu_v036.json --model-root "$HCU_VLLM_MODEL_ROOT" --devices 0,1 --out results/dcp --compare-graphs
python -m tools.vllm_model_suite pcp2-ep-mtp3 pcp2-ep-mtp3-flashmla --manifest tests/manifests/vllm_hcu_v036.json --model-root "$HCU_VLLM_MODEL_ROOT" --devices 0,1 --out results/pcp --compare-graphs
```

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
对 Step-5 等在提示中已开启思考的模型，分别验证流式和非流式工具调用。检查最终
usage 中的思考 token 数为正整数且不超过该次输出总数。流式返回必须有结束事件，
并合并为一个函数与一组有效参数。只保留计数及判定结果。
对于图模式，检查 `worker_adjustments` 和实测调度次数。若服务仍显示
`FULL_AND_PIECEWISE`，而 Worker 已因后端能力切到 `PIECEWISE`，须分别
记录两者。不得更改预期模式来消除双图验收失败，也不得强制后端使用不支持的 FULL。
Core 若因缺少可编译子模块和可分段图而在加载后改为 `FULL_DECODE_ONLY`，
需保留 Worker 的原始决策。即使表头仍是双图且出现两类调度，也不得通过。
只有实际记录该警告时才能归因于 Core 降级。若仅缺少分段调度，先查观测窗口和请求形状。
支持分段执行的模型可单独用官方 `VLLM_USE_BREAKABLE_CUDAGRAPH=1` 对照，
保留原始结果，重新验证同轮的图调度、精度和 MTP。

```bash
python -m tools.vllm_tool_probe "$PORT" "$MODEL" --compute-order --require-reasoning-usage
python -m tools.vllm_tool_probe "$PORT" "$MODEL" --compute-order --require-reasoning-usage --stream
```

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
对输出 DSpark 回执的 Layer Split 路径，给 EvalScope 验证器加
`--verify-chat-window --verify-dspark-receipts`，保留同轮 P、D 两端从启动开始的完整日志。
按启动记录锁定两端调度器 PID、D 端工作进程和草稿组。用传输 ID 对齐 P、D 调度
窗口和 D 端唯一回执，核对上下文边界、块大小、DP 归属和各组页数。允许组号不同
和前缀命中导致的 D 端尾部缩短。32 题应得到 `paired_transfers=32`。
只核对 D 端的结果不能证明两端已配对。负例须覆盖请求数相同但 ID 不同或 DP 互换。
逐条和汇总回执的草稿字节数都不能小于页数。每组页数和每页大小可不同。
P 端计数反映传输提交次数，合批可能影响次数。D 端回执和传输字节数可用于定位差异，
不得代替 256 次提交的独立检查。单独诊断命令见 `docs/frameworks/vllm-ci-gates.md`。
若两次快照都只采集到部分 DP 引擎，即使传输总数正常也不能通过。
引擎数和每题发送数独立核对，逐 rank 归属还需对齐两端传输 ID 和分层日志。

GLM-5.4 用 glm47 解析推理和工具，先检查权重中的模板是否默认 max 且保留历史思考。
带视觉权重的 GLM-5.4 默认保留图文输入。单机 DP+EP 不要求禁用视觉。
复用 Core 0.36 的 GLM5 Next 多模态处理器时，服务使用 `VLLM_USE_RUST_FRONTEND=1`。
对 `FLASHMLA_SPARSE` 和 `fp8_ds_mla`，检查目标层与 MTP 层均声明双路读取能力。
Core V32 索引器按实际线性层格式选择。SlimQuant W4A8 沿用 CT 动态 INT8 的检查，主干与 MTP 都要覆盖。保留 HiSparse、DCP、PCP 写入和总控限制。分别验证索引权重加载和预热执行。

检查稀疏注意力选路时同时核对 Core 实例类型和主干索引器配置。旧权重可能保留 `deepseek_v3`，Core 已按 `index_topk` 使用 V3.2 层。覆盖主干、MTP、无索引器的普通 V3 和旧版双缓存子类。仅 Core 原层可按索引器识别单缓存协议，双缓存实现须显式声明能力。
首轮复用 Core 的稀疏索引与缓存写入。后续轮次的前缀、滑窗使用各自页表、
实际页步长和调度元数据，合并前核对自然对数 LSE。用非连续物理页和变化的
逻辑索引回放默认图。核验 PCP 收集后的实际序列位置和空分片集合通信。
两端分别检查包来源。Rust 渲染、整模图文回答、PD 传输与代码精度分开记录。
优先使用 Core 的 KV 自动分配。不要从其他模型沿用固定 KV 字节数。对比显式预算时
先核对当前上下文和 KV 类型所需容量，分别记录权重加载、KV 初始化和图文精度。
仅纯文本对照组使用 `--language-model-only`，单独记录其精度和显存。
在服务所在机器运行 `python -m tools.vllm_image_probe --model "$MODEL"`，
核对相同问题换三张纯色图后均能答对。单独记录 Rust 预处理和引擎回答。
升级处理器时加 `--sizes 224 448`，两组图片使用相同提示词，逐组检查三色回答。
保留每组的 prompt token 数以定位缩放差异，单一分辨率通过不能替代另一组。
分辨率只能各测一次，重复试验单独保存每次回执。长图像序列诊断可用
`--sizes 224 448 896`，逐项核对 `finish_reason`、标签和输入长度。
长度截断的正确标签仍判失败。只记录固定词表中的答案，禁止输出自由文本或思维链。
仅预处理 HTTP 200、文本评测或图文请求返回空答案均不能视为视觉通过。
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

稀疏索引按实际算子检查默认参数、块布局和并行范围。GLM、C4 和 V4.1 共享
解码工作区准入规则。核内归约各头分数的实现按行数和上下文宽度预留，保留
Core 的 TopK 临时空间。逐头写出分数的实现必须保留头维。仅在对应算子私有
绑定中选择，不能修改 Core 全局变量。用长上下文和不同草稿宽度验证预热形状，
再用缩短序列的图回放检查复用工作区是否残留旧分数。
v0.36 的直接 Triton 入口只读块平铺布局，SHUFFLE 多 token 解码走可识别布局的
上游调度入口。禁止伪造架构或全局打开 AITER 代替硬件检查。用真实主模型、MTP
和输入变化后的重放分别验证。大权重先核算打包和展开的显存差异，逐卡记录权重、
通信、KV 和图模式。加载完成、成功服务、精度通过分别记录。

PD 分离和 KV 卸载的首选 CI 为 `vllm-mooncake`。用配套 wheel 及固定版本的
上游代理，在两卡上分别跑 MooncakeConnector 和 MooncakeStoreConnector。
PD 和 Store 在启动 master、代理和引擎之前共用同一次权重与卡型检查。
保留两张卡的顺序、实际架构和权重精度，核对预留卡与可见设备。
只有两张卡均为 gfx938 才测试 FP8 权重。不要据此限制其他卡的 FP8 KV、W4A8 或 INT8 权重。
双节点上卡前，在各自实际推理容器中运行
`python -m tools.vllm_pd_checkpoint scan "$MODEL"`，在模型目录外分别保存为
`p.json` 和 `d.json`。收集到同一目录后运行
`python -m tools.vllm_pd_checkpoint compare p.json d.json`。默认只比较配置、分词器、
索引和分片结构。不同来源的权重需要在两端扫描时加 `--full` 做完整字节复核，
或比较已验证的逐分片 SHA-256 清单。不能用目录名、权重总量或 header 证明内容一致。
共享盘迟挂载时，宿主机和容器可能看到不同目录。先核实容器内实际文件和卡的使用者，
启动期间有其他任务抢先占卡时撤下自己冲突的一端，待可用再启动。

gfx938 + vLLM 0.36 + TileLang 0.1.15 的 DTK 26.10 构建上，Core 的
`mhc_pre_delayed_tilelang` 在 P、D 两端都可能触发 ThreadSync。用缺省启动命令实测
Adapter 现有 AITER 路径，验证双端实际预热、图分派、权重与 EvalScope 结果。
升级 TileLang 后优先复验官方实现。显式 `stock`、`torch`、`aiter` 和总控优先级
保持不变。禁止捕获任意编译错误后静默改路。

gfx928、gfx936 在同一版本组合下缺少 TileLang mHC 所用的打包 BF16 转换指令。
总控关闭时也要核对 Core 的能力判断、构造器直接注册的预热以及 HIP 的 Torch /
Triton 回退。保留归一化，不注册额外优化，不关闭其他 JIT。显式
`HCU_VLLM_MHC_IMPL=stock` 用于未修正的 Core 对照。按编译器和指令能力判断，
不按模型名或 TP 度数放行。更换编译器后重新验证。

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
多机同时上线后仍须逐机分组。并行批次启动前，按实际获配的空闲卡集合跑完整分组预检。
例如 `python -m tools.hcu_ci_preflight --devices 0,1,2,3,4,5,6,7 --group auto=0 --group numa=1 --group frontend=2 --group device=3 --group pp2tp2=4,5,6,7`。
预留卡、繁忙卡不进入本轮集合。预检只检查计划，不能锁卡。启动后核对工作进程、显存及日志，
区分排队、加载、执行和完成。卡空出时及时补位，有资源瓶颈或无独立任务则记录原因。
vLLM CI 交接设备时用 `--wait-for-release` 短暂复查原分配。统一使用
`tools.hcu_ci_preflight.RELEASE_RECHECKS`，禁止临时换卡或忽略占用。
缺卡、重复行、非法读数立即失败。持续占用记录为资源预检失败，不计入算子通过率。
推理命令沿用官方选项，设备掩码属于调度环境。共享文件系统、CPU、内存出现瓶颈时错开加载和编译。

Qwen3.5 的 TP2+EP+MTP3 和 PP2 复验使用 `tests/manifests/vllm_q35_mtp_v036.json`。
`model_sampling: true` 让服务读取权重默认采样，保留种子和输出预算。检查模型卡和
`generation_config.json` 的差异。该清单的通用思考请求另用 `chat_presence_penalty: 1.5`，
只向聊天请求添加 `presence_penalty`。保持原始权重配置和服务参数不变。不要把这个值用于
所有模型或套用到 HumanEval 编程任务。复核 `chat_options`，用相同的采样参数做配对。
不要因为贪心截断就降低
完整性要求。保留原失败记录，用同一预算对照采样，并核实 G1–G4、思考、工具和 MTP 接受计数。
旧清单仍按贪心运行。FP8 权重用例仅在 gfx938 单独点选。
Qwen3.5 的本地 FA + MTP3 单独点选 `q35-bf-tp2-ep-mtp3-fa` 或
`q35-int8-tp2-ep-mtp3-fa`，保留默认后端组对照。普通 MTP3 按 Core 的继承逻辑，
只在主模型指定一次 `--attention-backend FLASH_ATTN`，保留
`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`。
不额外指定视觉编码器或 GDN 后端。默认组也不指定主模型注意力后端。
其他草稿方法按官方能力约束选择，保留用户显式覆盖。清单开启 `verify_mtp_attention`
时，同一推理进程的主模型语言层和草稿层均须在自注意力表中报告请求的后端。
单卡可由 `EngineCore` 打印层表，多卡查看 `Worker`，不得跨进程拼接证据。
视觉塔的 FLASH_ATTN、线性注意力的 GDN_ATTN、CLI 参数和包已安装都不能单独证明这一点。
核验层表之后还要检查三个位置的草稿接受数、工具响应、eager 与默认图对照。

启用可扩展 KV cache 和推测解码时，先用模型默认并发复现。若预热在
`apply_top_k_top_p_pytorch` 的排序阶段 OOM，核对实际验证行数、词表宽度和
Core 的分块上限。仅在 PyTorch 回退路径预留大批次排序空间，由 Core 决定各 rank
可提交的 KV 块数。保留已有的较大峰值、显式 KV 预算和原生 Triton 路径。
总控关闭时禁止启用优化算子，仍须为 Core 原生排序留出工作区。不要按模型或
卡型决定是否预留。不要拆分采样批次，按行切分可改变 top-p 边界的掩码。用独立进程验证总控和
`HCU_DISABLE_OPS=vllm_sampling`，记录预热后的临时显存和实际 KV 容量。
限制 `--max-num-seqs 64` 的对照单独报告，不能替代原始默认配置。
层表证明后端选择，底层本地 FA 的 BHSD、BSHD 及换输入图回放另查 Plugin 设备测试。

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
稠密 MLA 还要测试长前缀分块。显式指定与自动选择原生 TRITON_MLA 时，
若 KV B 投影使用 CT W8A8，输入应保留浮点类型直到投影自行量化。
用总开关开启和关闭两种状态检查，不能替换第三方后端或改动原本的浮点投影。
对独占的单机 Python 服务，验证 BF16 计算和 KV、稠密 MLA、TP2/4/8 同规模 EP、
DCP2 和 MTP3 的长后缀。保留访问日志、默认图策略和 `--cudagraph-metrics`，
DP、PP、PCP 均为 1，开启前缀缓存和分块预填充。R1 W4A8 V2 的实测命令见
[CI 门禁](../../docs/frameworks/vllm-ci-gates.md#dcp2-稠密-mla-的长后缀与-mtp3)，
这份权重使用 V2_6 分词器和官方 R1 工具模板，直接给出模板路径。
优先测本地 `--attention-backend FLASHMLA`，原生 `TRITON_MLA` 单独对照。
按同一 Worker 的主干和 MTP 层表验证实际后端与显式请求一致，禁止用预填充日志或
一个后端的通过记录代替另一个。八卡 AITER 组执行
`python -m tools.vllm_prefix_probe --model /model/DeepSeek-R1-0528-W4A8-V2 --dcp-long-suffix dcp-server.log --tp 8 --expected-moe-backend aiter`。
其他组按服务首个别名或模型路径及实际 TP 调整，仅显式约束 MoE 配置时传后端。
两种后缀各测四次，核对设备命中、实际计算量、同输入输出 ID 和三位置草稿计数。
每条同盐追加须在独立日志窗口内同时看到按引擎档位补齐的 PIECEWISE 长预填充和
宽度 4 的 FULL 解码。另存原始服务日志和探针 JSON。短请求或整段服务图统计不能替代。
Core 的注意力类缓存可能跨引擎配置复用。缓存键未包含的异步调度、图模式、MTP 和总开关由每个 builder 核对。用两个已分配的 HCU 运行 `HCU_GPU_IDS=0,1 OUTPUT_DIR=results/comm bash ci/vllm_extended.sh vllm-comm`。总开关打开时，两端须各提交 8 个 TRITON_MLA 校验值，覆盖拒绝 0 至 3 个草稿、混合长度、跨页和空分片。改变未来 KV 后，较早行必须保持不变。数值回归和整模 HumanEval 分开验收。
扩容时不能设置固定 KV 字节数。NUMA 绑定核对实际进程。preload 开启后禁止磁盘回退，重启消费端复核张量映射。单卡和双卡的 L1.5 清单分开执行，分配的设备数须与清单一致。

### 可扩展 KV 缓存的地址空间检查

保留官方默认和显式开关。自动模式在 Core 的单粒度检查通过后，按当前进程预算减去已加载权重，向上对齐设备粒度，试留虚拟地址并立即释放。只检查地址，不映射物理页。不能把某个 DTK 的容量边界写成卡型默认值。地址不足时经 Core 在所有 rank 一致回退，保留用户显存利用率。其他驱动错误和释放失败必须报错。

分别验证默认启动、显式 `--enable-extensible-kv-cache` 与 `--no-enable-extensible-kv-cache`。检查各 rank 一致性及预热后的 `Extended KV cache to N blocks`，记录有效块数和请求结果。静态回退成功单列，不能算作扩容通过。

自动策略回归使用 `vllm_autofit_v036.json` 的 `q3-8b-vmm-auto` 和 `q3-8b-vmm-fallback`。后者只在能复现地址限制的隔离环境运行。清单通过 `expected_kv_allocation` 声明预期，禁止用固定 KV 预算或显式开关改变被测路径。核查相同输入的短答、长文检索及退出情况。

### vLLM serve 参数与 CUDA Graph 验收

日常服务从 `vllm serve /models/Qwen3-8B` 开始。四卡用 `vllm serve /models/Qwen3-8B -tp 4`。自动适配上下文只加 `--max-model-len -1`。服务端通过已安装包的入口自动发现，不设置 `HCU_ADAPTER_HOST` 或 `VLLM_PLUGINS`，也不要求用户先运行 unset。检查实际选中的平台、注册的扩展和执行后端。若自动发现失败，修复打包或注册。隔离单测使用的变量不得泄漏到服务命令。文档先给最短启动命令，CI 复现参数和历史故障命令另列。

优先 BF16 计算。模型和引擎默认已选 BF16 时省略 --dtype。运行时检查引擎配置的 dtype 和 kv_cache_dtype 两个独立字段。gfx92a、gfx938、gfx946 用 fp8_e4m3，gfx928、gfx936 用 fp8_e5m2，支持打包缓存的 MLA 模型另测 fp8_ds_mla。AWQ 权重和 INT8 MoE 均需单独确认实际计算精度，保留已有 FP16 回归。动态 W8A8 参考官方 TritonExperts 的 INT8 分支，核对两次 GEMM 的 BF16 舍入和模型输出精度。

PP2 + MTP3 单独运行，保持默认图模式。核对两阶段 worker、SpeculativeConfig、/metrics 中的草稿数、接受数与三个位置的计数。分别记录 PCP2 + EP + MTP3 和 DCP2 + EP + MTP3。禁止用纯 PP 的结果替代复合策略。启动后的短回答不能替代 32 题并发回归。
四卡 PP2 与 TP2、EP、MTP3 的联合 CI 运行 `--compare-graphs --probe-logprobs`。
两次服务都要绑定实际命令、引擎配置、独立服务名和原始请求回执。
四卡 PP/MTP 复用 `tools.vllm_runtime_versions.check_versions`。逐一比对 eager 和默认图的
Core 完整版本与 `summary.packages.vllm`，保留本地构建后缀。独立验收允许缺省 Plugin，
安装后必须与目标版本匹配。Python、Rust 及各权重类型执行同一检查。
图模式验收先以原始日志核对快照前缀、偏移和摘要。降级决定要检查去色后的完整启动及运行日志，调度仅统计本轮。覆盖 Core 的 INFO、DEBUG 相对路径、彩色与无色格式，分别检查全量、分窗与 G5 回放。即使统计表出现 FULL 和 PIECEWISE，也不能忽略 Worker 已降级的告警。
验收 TP+EP 时，覆盖 Core 输出的嵌套 AttentionConfig 和 HiSparseConfig，校验字段及字面值类型。保留模型路径、Worker 秩、图调度、MTP 和请求窗口的交叉检查。仅重读同一轮证据时沿用原始分数，解析器修复不能记作新一轮推理。

Rust 模型探针和 EvalScope 统一调用 `vllm_parallel_profile.worker_dispatches`。
输出进程身份来自调度记录之外的独立启动日志。用启动时的 PP、PCP、TP 算出组内输出
rank，核对最后一个 PP 阶段的进程名、PID、DP 和 rank。禁止仅凭日志中出现过 PID 放行。
单卡 Rust 同时覆盖默认、显式 `uni` 与 `mp`。按启动参数确认执行器，进程内执行才接受
`EngineCore`。单卡无 EP 的 `mp` 须用独立的加载或捕获记录绑定唯一 `Worker` PID。
模型探针和 EvalScope 均要拒绝角色调换、未知或冲突 PID 和仅有预热调度记录的样例。
多卡仍校验完整并行坐标，不使用初始化前的通用 Worker 名称替代。
显式 Rust 0.36 工具测试省去无作用的 `--enable-auto-tool-choice`，保留模型的
`--tool-call-parser`。Python 或未指定前端仍传两项，两个前端都需要普通和流式工具回执。
将图窗口截止位置的服务统计与原始日志逐项复算，核对两条预填充的实际长度与次数。
输出 token 一致和整个 top-5 概率一致分开报告。缺回执的旧报告保留作诊断。
若 TP4 的预填充补齐改变结果，用 `tools.vllm_tp_reduction` 隔离 BF16 归约，
分别记录同尺寸重放、尾部变化和不同尺寸下的差异。批次不变只作独立诊断。
vLLM 0.36 的 GDN_ATTN 与 MTP 或 ReplaySSM 组合禁止开启 `VLLM_BATCH_INVARIANT=1`。
TP4 的 AITER AllReduce 专项单独执行，按模型调整隐藏维度。

```bash
HCU_AITER_AR=1 python -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m tools.vllm_tp_reduction --backend aiter --hidden-size 2560 --rounds 8
```

`--backend aiter` 要指定 `HCU_AITER_AR=1`，禁止叠加批次不变。沿用总控和算子开关，
核对四个 rank 确实调用 `AITER_CUSTOM` 且 `pynccl_calls` 为零。PyNCCL 跨尺寸差异
单列，固定顺序归约和 AITER 组要求 `shape_invariant=true`。算子形状不变不能替代
整模 G5，保留默认组结论并单独报告后端对照。参考 `docs/frameworks/vllm-ci-gates.md`。

长文命中前缀后若取码变化，记录实际分块、命中长度、补齐行数和 TP 后端。
用 `--prefill-rows COLD PADDED LIVE` 分别验证 eager 与图回放的有效行，
分开报告舍入误差、跨尺寸逐位一致性与整模正确率。先对照官方批次不变模式，
保留不兼容算子的能力检查，变更 MoE 后端须另列结果。限定 AllReduce 算法
只用于独立进程诊断，复核 AllGather 和 ReduceScatter，禁止改全局通信默认值。

验证时记录当前 Python 与 vllm 入口所在环境、安装的两仓版本和实际命中路径，禁止从 PATH 借用另一版本的 CLI。默认启动先做真实请求，再单独测有显存上限的边界条件。从新终端复验，既查 CLI 位置也查包导入来源，防止镜像的 PYTHONPATH 遮蔽本地 wheel。并发测试隔离各自的打包目录。

v0.36 的 Qwen4 QSA 从官方 qsa_indexer 取得元数据和缓存，沿用 get_kv_cache_config 的 manager_config，仅替换必要的 spec。图调度分别验按解码宽度和按 token 数索引的路径。HCU FP8 KV 匹配复用 Adapter 的 FP8_KV_DTYPE。架构匹配后还要检查本地算子可用性。配置测试、设备测试、模型精度分开记录。

AITER 普通 AllReduce 由总控和算子开关共同控制。选用时默认分发上限为 8 MiB，显式配置优先。不要改写全局环境、融合算子或 IPC 缓冲区大小。双卡分别跑 Adapter 仓的以下两条专项命令，核对阈值两侧、通信结果和改变输入后的图重放。记录延时和拓扑，不能由一组测量推断所有卡型的最优值。

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe
HCU_AITER_AR=1 python -m torch.distributed.run --standalone --nproc_per_node=2 -m tools.vllm_ar_probe --adapter
```

Adapter 探针和 Worker 一样先调用 vLLM 的 `load_general_plugins()`，再读取已生效的 AR 策略。单独调用算子安装函数可能在 mHC 注册前失败。原生和 Adapter 各用新进程，分别记录 8 MiB 两侧的选路与双 rank 图重放。

包装层拒绝超限输入只代表未准入。回退验收运行 `tools.vllm_tp_reduction --check-boundary`，
按 CI 文档覆盖启用、Core 禁用、子开关禁用和总控禁用四组。逐 rank 检查 AITER 和
PyNCCL 的实际调用、上下界数值及改变输入后的图重放。前两档包含 8 MiB 等号。
普通 TP、MoE、DP 和跨节点通信独立选路，不因一组算子通过就给全部进程开启 AITER AR。

1. 先看目标版本 `vllm serve --help` 和已安装代码。使用官方 CLI、官方键名及默认值。只为模型契约、设备分配、复现或验证目标加参数，并在 MR 标明原因。TP=1 省略 TP。TP=4 在已分配的前四张卡上用 `-tp 4`，不再附加可见卡变量。仅共享节点指定非默认卡、隔离测试或调度器要求时显式限制设备。CI 的回环地址、端口、模型名、上下文和并发上限只用于测试。
2. 不默认添加 `--trust-remote-code`、`--dtype`、`--enable-prefix-caching`、`--compilation-config`、`--enforce-eager` 或固定 KV 预算。扩容测试禁止固定 KV 容量。专项验证才显式选择后端、KV 类型和并行策略。已有参数能表达的意图不再加私有变量。自定义优化必须尊重 `VLLM_HCU_USE_CUSTOM_OPS` 与单算子禁用设置。
   所有模型的默认图组均由 Core 解析模式，Python 仅追加 `--cudagraph-metrics` 采集统计，Rust 另接 Worker 观测。普通 MTP 沿用主干配置，保留用户显式覆盖。对照 `FULL_AND_PIECEWISE` 时，核对同一请求窗口内的 FULL、PIECEWISE 和 NONE 次数，单列后端降级。新增模型清单须通过 `test_graph_observation_preserves_core_defaults_across_model_manifests`，硬件验收另跑 G5。
3. 每个主要模型族先走默认图模式，再用相同权重、输入、预算、并行度做 eager 对照。Adapter 仓库运行 `python -m tools.vllm_model_suite --compare-graphs --manifest tests/manifests/vllm_frontends_v036.json --model-root /llm-models-2 --out results/graphs`。默认进程仅加官方 `--cudagraph-metrics` 采集证据。短预填充、解码、变更输入和长请求都要测。核对捕获完成、实际运行模式、FULL/PIECEWISE 调度计数和输出。降级、仅完成捕获、超时或缺少指标均须单列，不得计为双模式通过。统计反映调度次数，不能当作底层 HIP 图 launch 次数。
4. MR 分开列出实际运行命令、硬件、两仓提交、对应结果与限制。HumanEval 32 题保留题号级记录，分数变化必须回查。算子图重放、模型图调度、端到端精度是三种独立证据。
- DCP2 长后缀的 8 次请求各自按输出预算、草稿步数与各位置接受量核对 MTP。
  只对两次同盐追加检查图调度，异步提前调度不能计入已接受草稿。主干和草稿的
  注意力层表必须来自本轮 TP 和 EP 进程组中同名、同 PID 的同一个 Worker。
  生成 64 个 token 却记录接受 339 个、借用其他 PID 或 EngineCore 的表都要拒绝。
- 整模精度按同一版本、同一服务的 EvalScope HumanEval/0–31 单独记录。启动探针
  和重复问答只计为冒烟测试。多机 mp 关停逐节点核对 Worker 退出、日志与显存，
  任一节点升级到 SIGKILL 即判退出失败，即使各节点主进程都返回 0。
  多机 mp 先确认请求排空，再同步通知各节点的父进程。远端 Worker 收到父进程退出通知后仍卡在 RPC 时，
  用真实 MessageQueue 的回环连接复现空闲取消，分别检查消息接收、显式超时和无数据唤醒。
  同时核对主节点和 headless 节点的 Worker 退出、显存回落及 TCPStore 日志，不放宽退出上限。
5. `--max-model-len -1` 和 `auto` 由官方做容量适配。普通启动可省略长度。专项验证分别覆盖完整上下文可容纳、受限 KV 池缩短、可扩展 KV 预热后二次计算。核对引擎决策、`/v1/models` 的最终正整数和长请求。用 Adapter 的 `python -m tools.vllm_model_suite --manifest tests/manifests/vllm_autofit_v036.json --model-root /models --out results/autofit`，只在缩短用例中单独施加 2 GiB KV 上限。

6. 运行 L2 前同时核对 CLI 路径、脚本实际使用的 Python 和 wheel 来源。复制虚拟环境会留下旧解释器路径。将不匹配的结果单独记录并重跑。
7. 默认并发下验证温度采样。用 `verify_sampling` 覆盖 8、7、6、1、8 条提示，
保留默认调度器、原生 top-k/top-p 和真实图模式。用服务日志核实实际宽度。
在 gfx928、gfx936、gfx938 上分别用默认配置和 `VLLM_HCU_USE_CUSTOM_OPS=0` 核对
可扩展 KV 的分配器选择。保留已启用的原生分配器是官方算子也需要的兼容措施。
只有可扩展 KV 已启用、实时状态明确为 False 且用户未指定
`expandable_segments` 时，才在 Worker 内保留此状态。不要要求服务命令设置
分配器变量。显式配置优先，无法读取状态时保持原配置。总控关闭时仍须禁用
可选算子和自动预算调整。运行 `tests/adapter/test_vllm_kv_cache.py` 后，
核对首个长预填充、缓存扩展、变批采样、实际图调度和退出。单列前缀精度，
不能把无显存错误当成输出一致。手动压到四路并发的结果只能用于定位。
如预热成功却在真实请求中显存不足，保持同一模型、默认图、并发和输入，
分别对照 KV 预算与分配器，记录各 rank 扩容量、Torch 上限和出错算子。
回归时去掉诊断变量，用原命令完成整轮请求，再检查退出和显存回落。

### 复核 L1 和 L1.5

- 跨机恢复环境时按目标机实际安装的包重建依赖链接。用 `find "$VENDOR" -xtype l` 核对失效链接，尤其是 Mooncake 和 DeepEP 的普通版与 SHCA 版。失效的 dist-info 链接仍可能被 Python 当作已安装的发行包。保留目标机的原始安装，在独立环境修正链接后重新跑完整分片。
- LightOp C4 仅在 gfx938 跑四组数值与 Graph。其余四种已知架构用实际设备验证原生入口拒绝调用。报告须分列拒绝、数值、回放结果，不能将全跳过视为通过。
- gfx936 和 gfx938 的 L1 均运行 `test_vllm_expert_replay.py`。使用合成张量检查 vLLM 0.36 的标准及 batched 专家、FP16 与 BF16 工作区和变输入回放。该项只验证算子，FP8 模型仍限 gfx938。

- vLLM 0.36 的 `ci/vllm_host_lane.sh` 自动补两组原生契约。GLM 从安装包推导
  `VLLM_TARGET_ROOT`（含 `vllm/` 的目录），也可显式指定对应的 Core 源码根目录。
  它补跑 CPU 任务缺少上游源码时无法验证的 5 项，包含 V3.2 注意力构造和查询精度检查。
  配置通过不能证明实际模型选择了该后端。
  稀疏 MLA 在 gfx936 运行 6 项，gfx938 另测 2 项掩码写回。gfx928、gfx92a、gfx946
  记录 MLA 不适用，不计通过。缺少包、原生写入不符、图回放失败、漏测或意外跳过均阻断。
  每晚的 `observe` 仅观察原有宿主测试，两组新增契约失败仍返回非零。
  每组在独立解释器运行，以下环境变量只用于原生测试隔离，不加入服务命令。

```bash
export VLLM_TARGET_ROOT="$(HCU_ADAPTER_HOST=none python3 -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).resolve().parent.parent)')"
env -u _HCU_ADAPTER_ACTIVE_HOST HCU_ADAPTER_HOST=none VLLM_PLUGINS=none PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= python3 -m tools.vllm_lane --native tests/adapter/test_glm_flashmla_cpu.py
env -u _HCU_ADAPTER_ACTIVE_HOST HCU_ADAPTER_HOST=none VLLM_PLUGINS=none PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS= python3 -m tools.vllm_lane --native tests/kernels/test_mla_sparse_decode.py
```

- 迁移测试时同时检查两侧的归属。`tests/manifests/sglang_lane_vllm_host_exclusions.txt`
  的每个整文件和单独节点都要由 vLLM L1 接收一次。普通宿主清单已收录的文件保留原环境。
  新接收的契约在安装真实 Core 的独立进程运行，参数化节点须完整执行。空收集、跳过、
  测试失败和分片漏报均不能通过。检查显式受影响文件列表，避免 pytest 绕过整文件排除项。
  复核 INT8 时包含三维空批、空序列、非空输入和预量化输入，保留分区输出宽度与 TP 通信。
  这些契约在 CPU 上验证接口和形状，HCU 数值与图回放需要另测。
- 分片必须使用同一类卡。每片写入实际架构，`--summary` 直接读取分片记录，无需可见设备。
- 本地复测沿用 CI 构建提交的完整测试目录。离线测试需一并准备 `ci/`、`tools/`、`tests/`（含 `tests/tools/` 和夹具）、`docs/env-vars.md` 和相应技能文档。先校验安装包与测试代码的来源。缺文件时补齐同一提交，再用新目录重跑整轮，不能拼接不同轮次的分片。
- 用 PR 工作流的 `HCU_L1_TIMEOUT_SCALE` 复测。扩展发现套件包含独立解释器和 spawn 子进程，按文件累计计时。保留超时日志，区分文件级超时、子进程超时和断言失败。实测结果按卡型列出，不能用另一种卡的结果改写本卡的 `incomplete`。
- L1 在分片探测设备前自动核对入口。先运行 `HCU_ADAPTER_HOST=none python -c 'from tools.vllm_lane import check_host_discovery; check_host_discovery()'` 可单独检查环境。汇总与普通清单查询不触发预检。慢速节点可以设置 `HCU_L1_TIMEOUT_SCALE=3`，记录超时值。逐文件核对 `VLLM-RESULT`，缺任何文件都不能判定整轮通过。
- L1 宿主测试使用独立环境，先安装 Core 和 Adapter，保留真实的 `hcu_adapter` 通用入口。运行 `test_vllm_commit_fatal_discovery.py` 前，`hcu_adapter.extensions` 应为空，测试会自己安装三个探针。已装 Plugin 的环境会额外发现业务入口，单独设置 `VLLM_PLUGINS` 无法移除包元数据。保留断言，在另一份装有 Plugin 的环境做集成和 L2 验证。
- 单卡仍用 `bash ci/vllm_host_lane.sh 0`。分片时在同一提交、环境和卡型上给每片独占一张卡。以下示例使用两张 gfx938，卡号按实际分配调整。每轮新建共享目录，索引从 0 开始。全部结束后必须运行 `--summary` 核对当前完整清单。汇总拒绝空文件、缺片、重复或错位结果。检查 `incomplete` 的逐项原因，gfx936 专属测试另在对应机器补跑，保留每片日志。

```bash
export HCU_L1_SHARD_COUNT=2 HCU_L1_TIMEOUT_SCALE=2
export HCU_L1_SHARD_DIR="$(mktemp -d)"
HCU_L1_SHARD_INDEX=0 bash ci/vllm_host_lane.sh 0 >"$HCU_L1_SHARD_DIR/0.log" 2>&1 &
first=$!
HCU_L1_SHARD_INDEX=1 bash ci/vllm_host_lane.sh 1 >"$HCU_L1_SHARD_DIR/1.log" 2>&1 &
second=$!
wait "$first" || echo "第一片失败，请检查 0.log"
wait "$second" || echo "第二片失败，请检查 1.log"
bash ci/vllm_host_lane.sh --summary
```
- 在 gfx938 校验专家重放，先检查真实 ROCm 平台、Adapter DeepGEMM 桥和实际重放结果。不要伪造 NVIDIA capability，官方的 CUDA 工具链探针不能证明 HCU 后端可用。
- L1.5 按单卡和 TP2 分别审查报告中的 `cases` 和 `results`。v0.36 单卡清单有 17 组，其中 6 组再强制回退各跑一次，合计 23 组、235 次执行、200 个不同的 pytest 节点。TP2 preload 另有 3 个独立节点。完整矩阵共 238 次执行、203 个不同节点。更新清单时按节点去重，实际通过数以本轮报告为准。
- 单卡 `simple-kv-offload` 使用本地生成的小模型和 `TRITON_ATTN`，两项均为 eager。核对清空设备缓存后 Llama4 的 CPU 恢复命中 80 个 token、混合命中 16 个 token 及与冷请求的 logprobs，Gemma3 在并发请求和缓存替换后再次命中 128 个 token。此组只验证 CPU KV 恢复，双图回放与权重预载需分别验收。
- 完整单卡清单依赖 Qwen3.5-0.8B 和 opt-125m，TP2 只依赖后者。分盘时按优先级重复传入 `--model-root`。核对 `summary.json` 中 `local_models` 的目录和来源序号，保留首轮失败和完整复跑结果。
- 发布前分别记录构建用的 Git 提交、两仓 wheel、安装后的包位置、目标架构和真机结果。五个编译目标不等于五种卡都已实测。

### 新版本的 CI 顺序

L2 的 `--compare-frontends` 依次验证 Python 和 Rust，要求输出原始选择日志、Rust 启动证据和逐例输入长度。使用 `tests/manifests/vllm_frontends_v036.json` 复现。
CI 中把仅安装 Adapter 的插件发现探针和已安装 Plugin 的集成测试放在两个独立环境。探针应保留对额外 entry point 的拒绝检查。

1. 先保留基线清单和失败节点。对新 tag 重新收集 pytest node ID，核对改动后的断言和调用链，再更新源码哈希。禁止只换版本号或根据出错数量删除用例。
2. 单卡用 `vllm_l15_v036.json`。离线的 `--model-root` 下放 `Qwen/Qwen3.5-0.8B`，含索引引用的权重分片。独立双卡用 `vllm_l15_preload_tp2_v036.json` 和 `facebook/opt-125m`，检查启动失败、运行中退出及兄弟进程无响应。参见 `docs/frameworks/vllm-ci-gates.md`。
3. 可在不同设备和独立虚拟环境并行跑模型与单测。保留 wheel 哈希、源码提交、硬件、环境、每一层的结果和失败命令。单项修复后先重跑同一节点，再跑完整层。跳过、收集失败、未执行和成功分开汇报。
4. 使用实际日志核对扩容块数、NUMA 绑定、AWQ 内核和 Rust 子进程。gfx938 的 Qwen3-8B E4M3 在利用率 0.85 下短请求成功后并发 OOM，0.55 单独通过。两档都要回归，不能用低占用结果覆盖高占用失败。
5. 0.36 以 `hash_config` 和 `compile_factors` 测哈希。休眠通过 Core 的 `discardable_allocations` 判断整个分配可否丢弃，混合存活分配必须保留。保留 Adapter 与 Plugin 各自一条 MR，并持续更新命令。

验证 TP2 权重复用时，在空闲的双卡上单独执行手动车道 `vllm-preload`。
新增测试文件时，在 `tests/manifests/cpu_contracts.json` 登记分类并执行
`python ci/l0_gate.py`。模拟进程和日志的单测进入 CPU 合约，实机服务留在手动车道。
L1.5 的三条异常恢复用例不提供零拷贝证据。Preload 和 Mooncake 默认与 L2 共用
`HCU_VLLM_MODEL_ROOT`。同一份权重允许平铺或按模型家族挂载，优先平铺。兼容旧工作流
传入的本地默认根目录，其他自定义根目录严格隔离。显式模型路径优先。只跳过完全为空的
普通占位目录。符号链接、包含分片但缺配置的目录必须在原路径报错，不得换模型。
在两端分别复核模型、分片索引和启动日志。复测用新目录并保留预检的首个错误。

```bash
HCU_GPU_IDS=0,1 OUTPUT_DIR=results/vllm-preload bash ci/vllm_extended.sh vllm-preload
```

通过官方 preload 检查同一个 daemon 和两次独立服务进程，使用 ipc_cache，关闭 fallback，
按版本清单检查 Core 和已安装的 Plugin。两轮 `--max-num-seqs 64` 的客户端分别核对服务 PID、
端口、模型别名、EngineCore 实际配置、每个 rank 的映射数和输出。套接字目录与守护进程
匹配，Core 只记录首次存储导出，存储数与张量数不要求相等。客户端退出码必须为 0，
复核原始日志和退出记录。禁止借用其他轮次的成功结果，守护进程的 SIGTERM 例外不适用于客户端。
停止 preload 时只通知主管进程，由 Core 通知各个 rank。出现退出回调被打断、残留进程组或
残留套接字，均不得计为通过。禁止默认用进程组广播打断子进程的退出清理。
卡号重映射后只把物理序号传给 SMI 一次。Rust 前端和 Python
前端要使用同一模型、同一题序与生成参数，分别记录通过率和逐题差异。模型生成的程序只在隔离环境判分。
Mooncake Store 在发请求前和采样结束时都必须检查所有引擎的运行、排队请求数。
发请求后允许限时等待引擎空闲和外部 KV、回读计数先后到达。每次轮询都与上次快照核对，
包括引擎忙碌时的快照。指标缺失、已有序列消失、归属不符或计数倒退须直接失败。
最终增量仍以发请求前的空闲快照为准。

图对照分别记下两次启动是否指定 `VLLM_BATCH_INVARIANT` 或 `FA_BATCH_INVARIANCE_ENABLE`。
运行常规 G5 时两者均不设置，复核每份 result.json 的 `batch_invariance_env` 为空对象。
只在批次不变性专项显式开启本地 FA 的开关，eager 与图模式使用同一设置，另存结果。
比较布局时按题号对齐输入、正文、思考、停止原因及用量。遇到重复思考耗尽输出上限，
保留原窗口，另开窗口只改请求级 `thinking_token_budget`。不得用预算组覆盖默认结果。
固定探针在 eager 和图之间分叉时，核对各自的最高分及实际补齐形状。从该服务的预填充
档位中只补缺失的探针长度，保持解码形状不变作对照。不要把诊断档位设成生产默认。
环境设置只能说明请求了什么。实际是否支持批次不变性需要独立的算子或 Worker 验证。

跨机 PD 分开记录题目通过数、每题传输次数、外部 KV 命中与 RDMA 收发增量。
出现传输缺口时保留该窗口，用独立窗口复测，禁止补发无关请求凑齐计数。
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

DeepSeek V4 C4 的 TP 与独立 DP 路由、设备与缓存准入、共同 Core ABI
契约见 [C4 共同准入](../../docs/frameworks/vllm033-c4-shared-admission.md)。
对 Core 在各 TP rank 复制的索引器，按本地 Q、权重、缓存写入和压缩协议判断能力。
Flash 的 packed KV 在 TP 并行时应覆盖单机与跨机 DP 分组，不按历史部署的卡数组合列白名单。
单独核对 TP1、非 packed KV 和优化 provider 的约束。验证应区分通过建层、完成预热和图回放。
非目标模型在读取拓扑前返回；两种拓扑保留各自 operator、工作区与编译身份。
TP8 gfx938 仅在 Core 支持显式 provider 时使用 LightOp，否则与 gfx936 一样使用
私有 TP 算子限制 Torch prefill 临时张量。分页 MQA 在注册时绑定实际计分实现和
对应的预热预算。核内归约走 Core 的二维 logits 加 TopK 临时区；保留两阶段实现的
逐头预算。不得只改预热、截断上下文或依据模型名推断工作区。回归测试覆盖普通
解码、MTP 多行、页跨度和图回放，并验证其他算子的 Core 全局配置保持不变。
不得伪装架构、全局开启 AITER 或改写共享 Core callable；沿用既有 kill switch。
CPU 契约不是设备、Graph、并发或完整精度验收。各候选历史服务结果、截断与
配套 Core/native 交付限制仍以本分支已有验证文档为准，不因本次修复自动转绿。

vLLM 的 OOT 算子替换要同时核对模型构造时登记的 JIT 内核和运行时分派。
只在替换覆盖全部相关入口后排除原实现的预热。保留无关内核、原生模式、总开关和实际编译错误。
用构造器登记路径复现，验证不同输入的图回放。gfx936 上安装 0.36 后用
`python -P tests/tools/_probe_vllm_mhc_warmup.py` 对照 Core Torch 的 mHC 数值。
单卡算子验证和多卡整模结果分别记录。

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

## SGLang 1.0.0 / 1.0.1 的 Qwen3 工具调用边界

`bridges/sglang_qwen3_parsers.py` 仅替换 1.0.0 与 1.0.1 原生的 `qwen3` 和 `qwen3-thinking` 注册项。非流式回答若在 `</think>` 后跳过空白即开始调用，思考里的工具示例留在推理字段。缺少结束标记、参数内的字面结束标记和流式路径沿用宿主规则。升级时用 `tests/adapter/test_sglang_qwen3_parsers.py` 核对 [上游修复](https://github.com/sgl-project/sglang/pull/60716) 和自定义注册的优先级。

## SGLang 1.0.0 的 Qwen4 解析器

`--reasoning-parser auto --tool-call-parser auto` 由 `bridges/sglang_qwen4_parsers.py` 按模型配置或官方 Jinja 模板识别。调度进程和 HTTP worker 各自注册检测器，OpenAI Chat 请求保留推理和工具边界。不要按权重目录名匹配。升级宿主时用 `tests/adapter/test_sglang_qwen4_parsers.py` 核对原生注册、导入顺序和流式解析。

## vLLM 0.33 MiniMax / GLM 迁移案例

**非量化 AITER EP 要复用公共能力检查。** 新模型或并行度首次失败时，先确定
拒绝来自分片、掩码、权重布局还是执行内核。模型名和实测的矩阵尺寸只用于
回归样例。不要把一个成功的整模命令翻译成新的固定尺寸白名单。
gfx936 的 BF16 SiLU 走显式 AITER，检查静态均分、rank、总专家与本地专家、
并行拓扑、无填充和对齐，再用真实分片查询本机 AITER 的 raw 布局。
布局查询可按配置缓存，不能替代对实际 token 数的执行选型和数值验证。
跨架构复用前先核对哨兵语义。不得由 gfx936 的结果推断其他架构通过。
单测至少覆盖原失败分片、另一组不同尺寸、厂商拒绝和不均分反例。
再逐 rank 对照独立参考值、无本地命中及变输入图回放。整模另验原并行度、
多模态、MTP 和同轮 HumanEval，其他并行度的结果单独记录。

BW1000 非量化 AITER EP 历史样例中，Qwen3-VL-30B-A3B-Instruct 为 EP2、128/64 专家、
H2048/N768。BW1000 复测服务真实生成通过，HumanEval 0–99 为 97/100，
请求错误和截断均为 0；这是文本子集实测，不代表多模态或 164 题成绩。
MiniMax-M2.5 BF16 为 EP8、256/32 专家、H3072/N1536。
真实生成通过，HumanEval 0–99 为 94/100（历史 95/100），请求错误 0、
截断 5。即使请求 `enable_thinking=false`，100 题仍均有 reasoning。
只验证显式 AITER、BF16 SiLU、top8、DP/PCP/SP=1 的原配方。复用 Core 的
placement 和已有 `das_hcu_aiter_ep4` 注册入口，不维护第二份按 rank 缓存的掩码。
Core 传入包含末尾哨兵的掩码长度。raw layout 查询及执行统一调用
`_vendor_mask_size`：gfx936 只计真实专家，gfx938 保留哨兵。不要在
模型准入层提前扣除哨兵。v0.36 的 raw BF16 SiLU EP2/4/8 在 gfx936 和 gfx938 上按均分、`allgather_reducescatter` 和安装包的布局查询结果准入。新增形状不得按模型名或维度追加白名单。旧版平台和已支持的 EP4 IPC 保留原契约。单卡逐分片回放、跨卡通信和整模精度必须分别记录。先跑 `tests/adapter/test_vllm_moe_aiter*.py`，再验证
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
用同一轮的启动命令、设备分配、模型别名及 Core 日志核对 TP 和 EP。
检查 API、引擎与各 Worker 的进程号、组大小及实际 TP/EP 坐标。仅有命令行参数、
rank 0 的 EP 组或独立的 PP 逐 token 对照，均不能证明双卡按预期执行。复用现有服务日志。
`vllm-numerics` 固定权重字节和输入。开启、默认、关闭分别使用独立进程。
报告应为 `vllm-bf16-switch-top20-v1`，不要把独立 LightOp 探针命中计入模型调用。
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

### v0.33 GLM SlimQuant MTP packed-KV draft routing

For gfx936/gfx938 GLM DSA with FLASHMLA_SPARSE and fp8_ds_mla, select the existing Core DeepSeekMTPModel on a private draft HF configuration copy. The platform DeepseekV32MTPModel uses a different sparse reader that does not consume the packed 656-byte KV record (512 FP8 NoPE bytes, 16 scale bytes, 128 BF16 RoPE bytes). Preserving only MRV1 tuple recognition does not qualify the cache layout. Do not rewrite the tuple method, global registry or original shared HF config. Unknown draft architectures must fail before target config mutation. Main/draft cache and indexer metadata remain Core-owned.

In vLLM 0.36, mixed MTP verification lengths such as [4, 1] can route a short
sparse prefix through Core's dense context projection. After the selector
resolves the HCU sparse backend, reuse the MLA W8A8 activation dtype guard
for both automatic and explicit selection. Check the actual activation
entering kv_b_proj, including a prefix that spans two pages. Quantize once
in the linear method. Keep foreign backends and other weight formats intact.
Retire this guard when Core preserves the projection's floating input.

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

### HCU 稀疏 MLA 的部署与验收

- HCU 的稀疏 MLA 服务优先使用 `--attention-backend FLASHMLA_SPARSE`。GLM-5.3
  Channel INT4 W4A8 的目标配置还要显式加 `--kv-cache-dtype fp8_ds_mla`。
  两项同时写进单机、P 端和 D 端的复现命令。普通稠密 MLA、GQA、其他 KV
  布局按各自的模型和硬件能力选择，不要全局改写 vLLM 的默认值。
- v0.36 的 `glm_moe_dsa` 与 `deepseek_v32` 共用 V3.2 构造器。显式选择上述组合
  时，在实例化前交给 Core 选择后端，保留平台的索引器、PCP 收集、权重加载和 MTP。
  验证查询精度由实际后端能力决定。每行 KV 包含 512 字节 FP8、16 字节缩放值
  和 128 字节 BF16 旋转位置编码，共 656 字节。不要把它传给普通 FP8 读取器，
  不要伪造卡型或删除其他内核的设备检查。
- 长上下文启动显存不足时，先用调用栈区分索引器工作区、KV 预留和图捕获。
  沿用 Core 的行数上限、工作区管理、预热后跨 rank 取最小块数和自动长度回算。
  只有实际在内核内完成头归约的打分路径才能按行预留。保留分阶段后端的按头缓冲，
  不全局修改平台标志。单步与 MTP 均需覆盖每请求和每步长度、图回放及锁定工作区。
  使用原始并发和最大长度重测，分别报告工作区峰值、实际扩容日志和整模请求结果。
- 稀疏 MLA 的 Top-K 同步按索引组和并行方式选路，禁止使用模型名白名单。
  默认图启动时若出现 `cannot pickle 'torch.Event'` 或外部事件索引失效，核对实际
  编译图中 `set_logical_topk_ready` 的生产者与消费者。普通 D576 同流转换须保留
  物理页跨度、有效计数、共享逻辑索引及逐层 KV 精度。HiSparse、PCP、DCP、D512
  独立验证。关闭 AOT 只用于对照，须恢复默认编译验证预热、图回放和 MTP。
- V3.2 主干和 MTP 需核对实际索引缓存写入类、插入责任及索引头数。构造时 KV 仍是
  占位张量，不能据此推断 NORMAL 或 SHUFFLE，也不能从专家量化格式猜测布局。
  同一组权重名称下可能使用不同 Core 入口。H32 和 H64 分别验证首次前向和多步解码，
  保留总控关闭、PCP 和已绑定算子路径。不能以加载成功代替预热和实际请求。
- GLM5Next 的本机 Kpool 与 FlashMLA 应共享通道量化的布局检查。通过
  `supports_glm5next_packed_nope` 验证实际查询精度、KV 格式、维度和并行策略。
  分别测 INT4 和 INT8，不从权重位宽推断 KV 布局。保留独立的 P/D 和 MTP 约束。
  D512 准入须核对 Core 实际注册的索引器、所选 Top-K 所需算子和每卡头数。
  同时覆盖旧版、缺失及新版 Plugin，总开关关闭和显式 Top-K。缺能力时在建层前
  或构造时说明原因，禁止用型号、架构或版本白名单推断首次前向可执行。
- 在 gfx936 上单独验证显式 `glm53-channel-int4` 的 TP8 路径。直接用未改写的
  `GlmMoeDsaForCausalLM` 配置验证索引器，确认 FP8 预填充和 SHUFFLE 解码。
  分开记录分片加载、首次前向、短请求、超过 2048 token 的预填充和后续解码。
  不把这条路径的结果用于 EP、MTP 或其他并行策略。
- GLM-5.4 Loop 的多组缓存、滑窗和 LSE 合并需单独验证。DeepSeek V4/V4.1
  有独立压缩缓存路径。不得把 V3.2 路径的通过结果外推到这些模型。
- 先对照 [HCU cookbook 中对应的权重、卡型和并行策略](https://github.com/HYGON-AI/inference-cookbook-das/blob/main/docs/model-deployment/vllm/glm-5.3.md)。
  记录参考版本与实测差异。0.28.1 的 BW1100 单机 W4A8 参考为 TP8+EP8、
  AITER MoE、块大小 64 和 MTP3。不能套用 Flash 版 FP8 权重的双节点结果。
  以当前 vLLM 的 CLI 和能力为准，逐项验证后再精简参数。
- 逐端核验启动配置、实际缓存布局、主干和启用 MTP 时的草稿层表、生成和图调度。
  省略参数后选择 `ROCM_AITER_MLA_SPARSE` 或 KV 显示 `auto` 时只记对照。
  目标组合失败、被降级或缺少证据时保留失败或未验证状态。记录限制并在公共
  组件中修复，禁止改写旧命令冒充复测。DeepEP 通信使用镜像内安装的 `deep_ep`
  包，按真实 rank 验证分发与合并，CPU 模拟结果单列。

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
- Verify paged reads as well as writes in `tests/adapter/cases/vllm_triton_kv_device.py`. Reuse the architecture expectations in `ci.vllm_kv_report.ARCHES`. Compare BF16 and the target cache format to logical-order attention before and after changing the prefix page, append slot and Q/K/V. L1 isolates the kernels with plugin discovery disabled. Test platform selection separately and keep service graph coverage distinct from kernel replay.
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
- Treat `vllm_lightop_scaled_mm` as a dispatch boundary. Record the architecture, dtype, M/N/K, bias, capture mode and actual provider. Trace the LightOp GEMM call independently of activation quantization. The gfx938 INT8 path tries native HIP for eligible small M, then direct hipBLASLt for eligible unbiased BF16 output, with official Triton fallback. Use gfx936 as a LightOp INT8 positive control. Check specialized projections and MoE separately.
- On gfx938 run tests/tools/_probe_vllm_scaled_mm_lightop.py with --output pointing to a fresh directory. Verify the dispatch observation, output error and changed-input graph replay separately. Vendor-eligible shapes are not a call count. The mixed INT8/FP8 probe belongs on gfx938. Test the master switch and malformed calls with tests/adapter/test_vllm_scaled_mm_bridge.py.

### v0.36 HiSparse registration and capacity

- Validate the four Core cache schemas and HIP dispatch before enabling HiSparse. Never load the legacy fragment into a Core 0.36 process, including when the Core wheel is incomplete.
- For QSA, ask Core to check the shared memory requirement before graph capture. Exercise a small Core case and the 10752-slot, 4 × 2051 union on a 64 KiB HCU. Only the latter needs the HCU global hash resolver in its own namespace. Use Core gather with the Core resolver. With the private resolver use the paired compact gather when available. Test changing resident and host rows on replay.
- Check the actual installed `sgl_kernel.hisparse_private` extension only when Core rejects the requested union for shared memory. The legacy `hisparse_ops` file alone cannot serve that case. Keep ordinary vLLM independent of this optional provider. In a matching DTK build checkout use `python setup_hip.py --hisparse-only build_ext --inplace` for an isolated retest. Verify the loaded artifact in a fresh process, then rerun the full Plugin device tier without reducing the union or skipping tests.
- Run the CPU provider tests and build both native fragments. Check installed wheels in fresh processes, including the disabled-op path. A valid schema alone cannot certify numerical results or device launch capacity.

### Verify inverse RoPE at the decode boundary

- For V4 sparse decode, check which rows the selected kernel actually rotates. A requested fusion flag alone cannot establish coverage. Compare the final attention output with Core's standalone inverse rotation at one row and at a multi-request verification batch. Run `tests/kernels/test_mla_sparse_decode.py::test_native_v4_decode_inverse_rope` on gfx936 and gfx938.
- Keep the correction local to the V4 caller that handles the unrotated suffix. Preserve native fused stores and shared operator bindings. Recheck the upstream return contract on each upgrade and retire the workaround when generic stores handle rotation. Verify both the global switch and `HCU_DISABLE_OPS=vllm_inverse_rope` in fresh processes.

### Captured collectives at shutdown

- Check termination on each node. A zero API return code or reclaimed memory cannot certify graceful Worker exit. Search for forced process termination and resource tracker warnings, including on the API node.
- For an RCCL finalize stall compare a plain reduction, a replay followed by graph release, and the same replay holding the graph alive. Keep the same ranks and shutdown order. Use Core's `CudaGraphManager.release_graphs()` on live target and draft managers before process-group teardown. Preserve Core cleanup on failure. Do not substitute a longer timeout for a graph-lifetime fix.

### Cross-node Mooncake evidence

- Check the active HCA, link layer, source route and GID on each host before serving. Test RDMA read and write in both directions inside the intended containers. A RoCEv2 port uses Ethernet even when verbs reports transport IB.
- For P/D, use one fresh request, a standalone reference and isolated P/D counters. Require an exact answer match, completed KV transfers, external tokens and no failed or expired requests. Correlate the local HCA counter with the Engine's protocol and device logs. A busy shared port alone does not identify the transfer.
- Compare HumanEval at the same concurrency and cache state. Report both results and failing task IDs. Keep device tests and model acceptance separate.

## vLLM 0.36 权重加载和升级验证

- 日常使用官方 `vllm serve /models/Qwen3-8B`。不要默认加加载参数、平台选择变量或可见卡掩码。CI 仅在隔离并发作业时指定分配的卡。按实际挂载点确认文件系统，不能根据目录名或卡型猜测。
- 注意力后端和量化适配保留 Core 的权重读取配置。未指定策略时保留 `None`，让 Core 根据文件系统和主存选择。不要从模型名称或卡型推断存储。对模型配置改写的回归测试应构造真实 `DefaultModelLoader`，覆盖默认、显式多线程、lazy、prefetch 和 eager。
- 对同一个 checkpoint、精度、TP、图模式和 KV 预算轮换四组。默认不传参数，多线程只传 `--model-loader-extra-config '{"enable_multithread_load":true}'`，预取只传 `--safetensors-load-strategy prefetch`，顺序读只传 `--safetensors-load-strategy eager`。多线程默认 8 个线程，受分片数限制。禁止与 prefetch 或 eager 组合。加载 eager 不关闭图，不能换成 `--enforce-eager`。
- Core 0.36 多线程 safetensors 迭代器不接收本地专家列表，勿叠加 `--enable-ep-weight-filter`。验证 EP 过滤时用默认读取做开关对照，核实跳过非本地专家权重且保留尺度。升级时重新核查迭代器参数和实际读取结果。
- 主干和 MTP 草稿分别记录权重加载、MoE 后端与量化格式。草稿省略 `moe_backend` 时继承主干设置。主干指定 `deep_gemm` 且草稿使用 Core INT8 时，用草稿 `"moe_backend":"auto"` 避免传入不支持的后端。先检查展开或重排后的权重大小，再分配并行任务。预取耗时、最慢 rank 的模型加载耗时和服务就绪耗时要分别记录。
- 本地 NVMe 保留默认。两台机器 Qwen3-8B 的 8 线程比预取快 0.01–0.72 秒，35B MoE 换卡后排序会反转。ParaStor 上 8B 预取约 137–140 秒，多线程约 140–185 秒，主机内存足够时优先试顺序读（11–17 秒）。按并发 rank、同时启动实例和最大分片预留主机内存。更换文件系统、存储负载、分片或版本后重测。
- 区分权重读取、模型初始化、编译、就绪和第一条有效回复。记录实际命中日志、缓存冷热和 HumanEval 32 逐题差异，不能相加重叠阶段或把预取线程耗时当权重耗时。单次最快不改变全局默认。新策略必须通过同一批功能和精度检查。
- 同配置复用一个服务完成健康检查、短长请求、图回放和精度。不同配置同时占用独立空闲卡，避免共享盘被并发读取压满。多轮同权重且显存充足可复用官方 `vllm preload` 和 `--load-format ipc_cache`。校验命中、禁用静默回退、单列守护进程初始化时间，结束时只回收本作业的服务、守护进程和私有缓存。

- Dispatch the NORMAL sparse indexer by page geometry, cache bytes, scale representation, write owner and parallel layout. If Core omits the layout, require the cache to explicitly report `uses_shuffled_layout=False`. Reject conflicting declarations. Resolve flexible page sizes with Core and verify the bound page before writing K. A packed manager block can span several kernel pages. Keep Core's insert, gather, metadata and Top-K. Verify both layout forms, strided pages, a changed K, graph replay with changed queries and lengths, and disabled custom ops. Never emulate another architecture or enable a route by checkpoint name.
