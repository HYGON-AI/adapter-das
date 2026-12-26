# vLLM L1.5 上游门禁与 L2 模型验收

入口全部归 Adapter，不修改 Core、Plugin 或上游测试。L1 宿主契约、L1.5 组件数值、L2 真实模型分别留证。

GLM-5.3-Flash 的模板即使收到 `enable_thinking=false` 也会产生思考段。
清单中的 `reasoning_parser` 会传给官方 `--reasoning-parser` 参数并开启思考。
检查响应中思考和最终答案确实分开，G3 仍要求最终答案精确匹配。保留
引擎 dtype、前端和请求计数，落盘前移除独立的思考文本。
该模型的多模态预处理依赖 Rust。对照测试中的 Python 进程按上游要求将
图片和视频上限设为零。两端对比相同的文本请求，Rust 保留其默认多模态能力。

```bash
python -m tools.vllm_model_suite glm53-sparse --manifest tests/manifests/vllm_fp8_v036.json --devices 0,1,2,3 --model-root /llm-models --compare-frontends --out results/glm53
```

### HumanEval 的完整性

`python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-thinking`
保留原始分数，分别列出触及输出上限的题号和没有最终文本的题号。两组可能
重叠，任意一组非空时检查失败。对于结构化输出，仅将非空的 text 段作为最终
回答。普通字符串也需包含非空白字符。CI 摘要不复制生成内容。

### 工具调用

下列三条命令用于没有独立思考字段的 GLM-4-32B-0414。服务启用工具解析后，
在另一终端分别运行。默认模式为 auto。named 的结束原因为 stop，另外两种
实际调用函数时应为 tool_calls。每次都校验唯一调用、函数名和整型参数。
自动选择与强制调用分开记录。

```bash
python -m tools.vllm_tool_probe 8000 /model/GLM-4-32B-0414 --without-thinking --tool-choice named
python -m tools.vllm_tool_probe 8000 /model/GLM-4-32B-0414 --without-thinking --tool-choice required
python -m tools.vllm_tool_probe 8000 /model/GLM-4-32B-0414 --without-thinking
```

直连远端预填充服务时，将示例中的 `192.0.2.10` 换成 P 端的主机名或 IP，端口仍单独传入。
冷缓存对照每次使用新的 `--cache-salt`。省略这两个选项时，探针连接 `127.0.0.1` 且请求中不包含 `cache_salt`。

```bash
python -m tools.vllm_tool_probe 8000 /model/GLM-4-32B-0414 --without-thinking --host 192.0.2.10 --cache-salt "$(cat /proc/sys/kernel/random/uuid)"
```

## L1 设备用例

单卡 BW1100 车道从 `cpu_contracts.json` 的 `gpu` 分类自动选取
`tests/kernels/test_vllm_*.py`，与宿主套件一样逐文件启动新解释器。
仅把适用于该设备且不需要显式启用 Plugin 的用例放入此组。
每个设备文件必须执行至少一个测试，全部节点通过；空收集、跳过、xfail、
xpass、过滤、超时或缺少执行统计均记 FAIL。传统宿主套件可按条件跳过，
没有通过节点时记 EMPTY。夜间 observe 保留失败记录，PR 沿用原阻断策略。
本地用 `python -m tools.vllm_lane` 查看清单，`bash ci/vllm_host_lane.sh 0` 执行。

## L1.5

`tests/manifests/vllm_l15_v036.json` 绑定官方 v0.36.0 commit `770a0d5eab903ce8c34f7fd24334cb190dabae94`。首批 20 个精确节点覆盖激活 4、RMSNorm 8、RoPE 4、KV cache 4，包含 FP16/BF16、残差、非连续输入及 FP8 cache。

另有 28 个 observe 节点构成五类组件矩阵。Dense 增加 HND 缓存和 head size 80，
MLA 覆盖非等长序列及带偏移的非对齐 CP gather，MoE 覆盖无效路由与非本地专家映射，
量化覆盖三维 FP8 分组输入，Mamba 覆盖有无 padding 的变长卷积和状态更新。
五组都设置 `check_fallback: true`，以未设置总控和
`VLLM_HCU_USE_CUSTOM_OPS=0` 的独立进程运行同一批上游断言。
以上九组共 48 个唯一节点、76 次调用。回退结果按 `-fallback` 单独留存。
这只验证对应配置的结果，特定 provider 的实际调用需要独立证据。

CI 只检出固定提交的 `tests/` 和根目录文件。拉取和检出各限时 5 分钟，
任一步传输失败都换新目录重试，总共最多 3 次。失败不跳过门禁。
每次 CI 执行使用独立临时目录，只汇总和上传本次的 `vllm-l15/`。
执行中取消时保留已完成的分组，标记 `interrupted: true` 和 `verdict: FAIL`；
没有报告时不推断测试从未执行，也不把中断计为一组测试。
`vllm-l15/workflow-summary.json` 和飞书区分准备阶段（`setup`）、
上游拉取（`upstream-checkout`）、测试依赖（`upstream-dependencies`）和执行后缺少报告（`execution`）。
这些状态不是算子用例结果。

测试、配置及 conftest 有 SHA256 绑定，执行前后均校验；tracked 上游源码修改会被拒绝。上游只提供原始 tests 和 fixtures，运行时仍加载安装版 DTK Core，不把 upstream/vllm 加入模块路径。每组独立进程，记录版本、路径、架构、精确节点、argv、JSON、JUnit 和原始日志。

组件用例直接构造 `VllmConfig`，不会进入服务/Worker 的初始化入口。门禁在 pytest 配置阶段先调用官方 `vllm.plugins.load_general_plugins()`，确保公开插件生命周期早于上游 fixture；初始化错误直接使该组失败，不关闭 Adapter 的健康检查。

```bash
git clone --depth 1 --branch v0.36.0 https://github.com/vllm-project/vllm.git /tmp/vllm-upstream-v036
python -m pip install --no-deps tblib
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v036 --collect-only --out results/vllm-l15-collect

# 设备必须已保留给本任务并且空闲。
python -m tools.hcu_ci_preflight --devices 0
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v036 --out results/vllm-l15
```

空选择、节点漂移、收集错误、超时、缺失报告、skip/xfail/xpass 均不能是 PASS。collect-only 成功只记 `COLLECTED`。首批组是 observe 候选，只有完成相应硬件验证才能改为 blocking；observe 只改变退出码，不改变 artifact 的失败状态，通知仍展示红色结果。当前没有 skip 白名单。

### 分组 FP8 专家回归

`tests/kernels/test_vllm_grouped_fp8.py` 覆盖有符号输入、非连续 scale、
空专家及空批次回放，对照 FP32 反量化并检查 padding 未写入。
`tests/adapter/test_vllm_expert_replay.py` 在 gfx938 和 vLLM 0.33.0 下
用独立子进程启用 Adapter 与 DeepGEMM 桥，执行真实 Core 的标准及
batched 专家。每种工作区精度检查三种组合、每组连续三轮变输入回放。
需要 DTK deepgemm，使用合成权重，不验证模型精度或通信。

## L2

`tests/manifests/vllm_l2_models.json` 的三个默认模型复用现有本地目录，均为 TP1：

| ID | 相对于 model-root 的目录 |
| --- | --- |
| q25-05b | qwen2.5/Qwen2.5-0.5B-Instruct |
| q3-32b | qwen3/Qwen3-32B |
| q3-30b-a3b | qwen3/Qwen3-30B-A3B |

```bash
python -m tools.hcu_ci_preflight --devices 0
python -m tools.vllm_model_suite q25-05b --devices 0 \
  --model-root /public/opendas/DL_DATA/llm-models --out results/vllm-l2

# 省略模型 ID 时，逐个执行完整默认清单。
python -m tools.vllm_model_suite --devices 0 --out results/vllm-l2-all
```

实际服务 argv 写入每个模型的 `result.json`，等价启动命令为：

```bash
vllm serve /public/opendas/DL_DATA/llm-models/qwen2.5/Qwen2.5-0.5B-Instruct \
  --served-model-name ci-q25-05b-UNIQUE_RUN_ID --host 127.0.0.1 --port 49123 \
  --trust-remote-code --tensor-parallel-size 1 --dtype bfloat16 \
  --gpu-memory-utilization 0.80 --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 4 --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
```

控制器创建新进程组、唯一模型名和空闲 loopback 端口，确认 `/v1/models` 返回本次身份后先预热，再验证四项：G1 启动存活、G2 非空正常生成、G3 算术精度锚点、G4 至少 2048 个实际 prompt token 的口令召回。四项全通过才是模型 PASS。HTTP 错误、截断、reasoning-only、缺失权重或缺少结果均不能通过。

G3 仅是 smoke 锚点，不代表 HumanEval、GPQA 或完整精度验收。Graph 的请求配置被留档，不把 CPU 控制器测试当作 Graph 实测。只清理本次创建的进程组，不按名称或端口全局 kill；设备必须已分配给本任务。

## EvalScope 1.16.0 的 32 题验收

模型配置先看官方说明和实际权重模板。思考模型要保留原生思考，分别核对推理解析器、
工具解析器和停止原因。HumanEval 使用原生代码题，另发一次真实工具请求。记录同一
轮的 32 项得分，不拼接不同种子或不同思考强度下的最佳结果。

以下示例在已安装配套 wheel 的推理容器中使用 Qwen3-8B。各终端从 Adapter 根目录
运行。容器中另外准备 Python 3.12 的评测环境和本地测试集。数据目录应包含原生
HumanEval 格式的 test.jsonl，题号为 HumanEval/0 至 HumanEval/31。核对两端文件哈希。

```bash
python3.12 -m venv /tmp/he036/env
/tmp/he036/env/bin/python -m pip install 'evalscope==1.16.0' 'datasets==4.1.1' pyyaml
sha256sum /tmp/he036/he32/test.jsonl
vllm serve /models/Qwen3-8B --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes
```

在容器另一个终端检查结构化工具调用。先算订单号的探针能区分直接返回参数与经过
推理后的调用。返回值仅保留状态、长度和用量，不执行模型请求的工具。

```bash
python -m tools.vllm_tool_probe 8000 /models/Qwen3-8B --compute-order --temperature 0.6 --top-p 0.95 --top-k 20 --seed 0
```

在 Docker **宿主机**签出的 Adapter 仓库运行下一条命令。先把 `CONTAINER` 设为自己
的推理容器名。只对可信镜像和已审核的工具代码执行。镜像需提供 /usr/local/bin/python。
评测驱动使用 EvalScope 自己的提示、提取器、测试和评分逻辑。每题在新的只读、无网络、
无宿主挂载的受限容器内运行。不要把 Docker socket 挂入模型容器。执行前核对固定评分器，
变更 EvalScope 版本要先复审隔离调用。每轮使用新目录，避免读取缓存。

```bash
python3 -m tools.vllm_evalscope_isolated "$CONTAINER" /tmp/he036/env --model /models/Qwen3-8B --api-url http://127.0.0.1:8000/v1 --api-key EMPTY --eval-type openai_api --dataset-args '{"humaneval":{"dataset_id":"/tmp/he036/he32"}}' --limit 32 --eval-batch-size 8 --generation-config '{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":1.5,"seed":0,"timeout":1800,"retries":0}' --work-dir qwen3 --no-timestamp
```

回到推理容器，从 Adapter 仓库运行。这里以 32 为严格门槛。正式 CI 要在运行前确定
对应场景的门槛。报告检查遇到截断、缺题、计分不一致或思考证据不足时返回非零。

```bash
/tmp/he036/env/bin/python -m tools.vllm_evalscope /tmp/he036/qwen3 --model /models/Qwen3-8B --require-thinking --minimum-passed 32 --expected-generation '{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":1.5,"seed":0,"timeout":1800,"retries":0}' > /tmp/he036/qwen3-summary.json
```

当 Step-5 等模型的聊天模板已包含思考起始标记时，上游解析器可能返回思考段却把思考 token 记成零。使用相同报告分别核对内容与计量。前者要求每题含非空、未遮蔽的结构化思考段，只保存字符数。后者仍要求服务端记录正数，不能用字符数替代。两个参数一起指定时必须同时满足两项要求。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-reasoning-content
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-thinking
```


`python -m tools.vllm_mooncake_probe` 默认给参考端和代理端各 32 个生成 token。
MiniMax M2 等始终开启思考的模型可在探针命令中追加 `--max-tokens 512`，两端共用这一正整数上限。
两端均须以 `stop` 结束，且 `message.content` 的正文或其中的 `text` 段拼接后须精确匹配回执号，只有思考内容时检查失败。

对于独占且每题一次生产端传输的 Mooncake P/D 评测，先完成直接与代理工具对照，再对
两端的 /metrics 各取一次快照。32 题结束后立即再次采集。检查命令追加
`--mooncake-metrics P.before P.after D.before D.after --draft-width 3`。参数顺序为
P 前、P 后、D 前、D 后。Hy4-preview MTP3 填 3，正式版 Hy4 DFly5 填 5。同步核对
请求日志、重试和网卡增量。多生产端需按实际拓扑计数，不能沿用一题一笔的假设。

### GLM-4-32B-0414 单函数调用

从官方 vLLM v0.36.0 检出目录取得模板，使用相同的 Hermes 解析器。先启动服务。

```bash
vllm serve /model/GLM-4-32B-0414 -tp 2 --enable-auto-tool-choice --tool-call-parser hermes --chat-template "$UPSTREAM/examples/tool_chat_template_hermes.jinja" --max-model-len 8192 --cudagraph-metrics --host 127.0.0.1 --port 19056
```

另开终端，从 Adapter 根目录分别检查自动选择、指定函数和必选函数。每次只允许一次调用，期望函数为 lookup_order，order_id 是整数 4731。该检查不会执行模型给出的函数。

```bash
python -m tools.vllm_tool_probe 19056 /model/GLM-4-32B-0414 --without-thinking --tool-choice auto --no-parallel-tool-calls
python -m tools.vllm_tool_probe 19056 /model/GLM-4-32B-0414 --without-thinking --tool-choice named --no-parallel-tool-calls
python -m tools.vllm_tool_probe 19056 /model/GLM-4-32B-0414 --without-thinking --tool-choice required --no-parallel-tool-calls
```

另跑一次去掉 `--no-parallel-tool-calls` 的三条命令，保留默认行为对照。该选项只向 API 请求写入 `parallel_tool_calls=false`。本轮在 gfx936 上单函数三项通过，默认行为下 required 达到长度上限。不要由单函数结果推断多函数能力。

## CI 与通知

PR 的 `vllm/ci-vllm/ci-all` 标签选择 L1 与 L1.5。常规 PR 不启动模型服务。
PR 手动任务沿用公共构建和共享目录。Nightly 使用独立构建产物。

### Nightly 构建与设备

在 HCU Nightly (K8s) 选择 `hosts=vllm` 只运行 vLLM。选择 `sglang` 时不申请
vLLM 构建和设备。定时或 `all` 运行时两边共用镜像配置，SGLang 标签解析失败只会
阻断依赖该标签的任务。

`vllm-build` 在构建池执行 L0 并编译一次。产物按运行 ID 和构建尝试号命名，保留
7 天。各消费任务检出同一提交，核对 L0 提交、Git 树和 wheel 文件名及内容的 SHA256
摘要后才安装。安装后校验包位置、Adapter 源码和 native 版本互锁。重试消费任务时
使用原构建输出的产物名。产物过期需重新运行整个工作流。单包 release 布局仅运行
vLLM L1，配对 wheel 的任务只在双包布局执行。

| Nightly 任务 | 显式设备 | 覆盖 |
|---|---|---|
| `vllm-lane`、`vllm-l15` | 各用 0 | 宿主与上游算子 |
| `vllm-l2` | 0 | 原有 TP1 四门。`vllm_l2_models` 只控制本任务 |
| `vllm-comm` | 0,1 | 双卡通信和显式 DeepEP LL 桥接 |
| `vllm-readiness`、`vllm-observe` | 各用 0 | 五类启动与小模型观察。默认 q25-05b，题集与基线按下文设置 |
| `vllm-numerics` | 0 | 固定 Qwen2.5-0.5B-Instruct，CPU FP32 对照和独立 FP8 探针 |
| `vllm-parallel` | 0,1 | 顺序启动 Qwen3-32B TP2、Qwen3-30B-A3B TP2 + EP2，各跑四门 |

双卡模型清单为 `tests/manifests/vllm_parallel_models.json`。MoE 使用
`--tensor-parallel-size 2 --enable-expert-parallel`，DP 为 1。保留命令、设备、
服务日志和四门结果。这些证据验证所选配置下的服务行为，不能证明命中了特定的
DeepEP 或 DeepGEMM 算子。可在已预留且空闲的两卡上复测：

```bash
python3 -m tools.hcu_ci_preflight --devices 0,1
HCU_ADAPTER_HOST=none VLLM_PLUGINS=hcu_adapter python3 -m tools.vllm_model_suite \
  --devices 0,1 --manifest tests/manifests/vllm_parallel_models.json --out results/vllm-parallel
```

新增的通信、就绪、观察、数值对照与双卡模型任务先采用观察模式。只允许测试步骤失败后继续
汇总，构建、下载、安装、设备检查和上传失败仍会使任务失败。见各任务
`results/vllm-*/workflow-summary.json` 和飞书卡片。观察失败或缺少报告显示红色。
安装后再次检查预留设备并创建全新的结果目录，两项均成功后才运行观察用例。
双卡验收以 `tests/manifests/vllm_parallel_models.json` 为准，每个模型都必须提供
`items` 判定和 G1–G4 明细。缺失或未通过的检查列在 `failed_checks` 中。
飞书缺少独立的 `models` 输出时回读 `summary.models`，明细不完整或两份结果
不一致时标红。手动 PR 扩展任务仍按原退出码判定。

CPU 回归验证控制器、HTTP 替身和进程生命周期。设备算子、模型准确率及性能的通过证据须来自相应硬件运行。

Qwen3 MoE 的真实 L2 另揭示一处宿主资格差异：旧 Core 的 LL BF16 router 预热仅凭 SM capability 和 CUTLASS 可导入就进入 CUDA-only JIT，而正常 GateLinear 前向已经要求 CUDA 后端。Adapter 在已核对的 v0.33 HCU 接口上修正该 kernel 的 `is_available()`，保留函数对象与已缓存别名；其他预热、通用 capability、共享 vendor cache 及 ROCm/Triton 前向不变。未知或已修复的 Core 接口保留原实现。这不是通过安装 quack 或关闭整个预热来跳过问题。

## 可选的单卡与双卡验收

在 `HCU MR CI (K8s)` 选择 workflow_dispatch 的对应 lane，可指定 PR 编号。
由公共 build 生成配套 wheel，验证任务按 build 输出的提交和 Git 树检出，
复用 vLLM 安装流程核验包来源及版本互锁。仅跑 vLLM 时无需解析 SGLang tag。
双卡通信在四卡池显式使用 0,1，模型就绪、小模型观察和数值对照各申请单卡。
PR 的 vLLM 验证要求 L0 和构建检出相同提交。若两次检出之间 PR 有更新，任务会报错，需基于新提交重新运行。
这些 PR 扩展任务也纳入 Nightly，常规 PR 标签和 SGLang 保持原有测试范围。

也可在已准备好 vLLM、DTK、Adapter 和 native wheel 的环境执行脚本。使用调度器
实际预留的物理卡号，输出目录必须是新目录。执行前检查设备，禁止自动换卡。
各任务只读取本地资源，结果与日志保存到本次输出目录。已安装的 native wheel
须与待测 checkout 配套，Python 源码从当前 checkout 导入。

| suite | 所需设备 | 验收内容 |
| --- | --- | --- |
| `vllm-comm` | 同节点两卡 | 两个总控值各启动一次 torchrun。AllGather 和 AllReduce 执行 eager 与三次变输入回放。显式 DeepEP LL 在两个设置下都需要 ABI 桥，检查 8 行与 3 行输入的专家计数和 BF16/FP8 回传。按 rank、行数与通信精度分别使用固定种子生成符号。每 128 通道一组，幅值取 1、1/2、1/4 或 1/8。前三行的幅值组合可区分全部 32 组，用来检查分组缩放因子错位。两路专家分别返回 x 和 −x，按 0.75 和 0.25 加权后应为 0.5x。 |
| `vllm-readiness` | 单卡 | 离线构造 Qwen3、Qwen3 MoE、DeepSeek V3 MLA、Qwen3 Next 纯 GDN 层与混合层。每个配置在独立进程分别启动 eager 和 FULL_DECODE_ONLY，校验捕获计数、单请求和混合长度双请求生成、模式间 token 一致性。 |
| `vllm-numerics` | 单卡 | 总控关闭、开启、默认三个进程，每组检查六条输入的 24 个生成位置 |
| `vllm-observe` | 单卡 | 对本地模型执行 L2 四门，追加固定算术题、交替后缀的长短请求和可选 GSM8K。默认使用 q25-05b，模型 ID 由 HCU_VLLM_MODEL_ID 选择。 |

```bash
HCU_GPU_IDS=0,1 OUTPUT_DIR=results/comm-1 bash ci/vllm_extended.sh vllm-comm
HCU_GPU_IDS=0 OUTPUT_DIR=results/engine-1 bash ci/vllm_extended.sh vllm-readiness
HCU_GPU_IDS=0 OUTPUT_DIR=results/numeric-1 bash ci/vllm_extended.sh vllm-numerics
HCU_GPU_IDS=0 OUTPUT_DIR=results/base bash ci/vllm_extended.sh vllm-observe
HCU_GPU_IDS=0 HCU_VLLM_BASELINE=results/base OUTPUT_DIR=results/candidate \
  bash ci/vllm_extended.sh vllm-observe
```

### 真实权重的精度与算子对照

单卡任务 `vllm-numerics` 复用 q25-05b 的本地 safetensors。每个 vLLM 进程在
BF16 eager 下处理相同的中英文短请求、512 和 2048 token 请求、重复输入与变更口令。
总控按 0、1、未设置分别启动，显式两组均打开 LightOp 单项开关以隔离总控影响。
每次运行前后核对权重和 tokenizer 字节摘要。CPU 进程禁用 Adapter 并隐藏设备，
以 Transformers FP32 eager 对各组自己的生成前缀逐位置重算。

`engine-*.json` 保存 token、Top20、实际观察到的部分 PyTorch 算子名称和调度次数。
`comparison.json` 记录首次 Top1 分歧的从零开始的位置、采样 logprob 误差、
greedy regret、Top20 和尾部概率差异。Top1 匹配率只作诊断。每组同时保留两套结果。

- `v1` 原样记录共享策略 `bf16-cpu-fp32-top20-v1` 的六项判定，包括
  Top20 逐候选最大 logprob 误差上限 0.15。SGLang 的判定保持不变。
- `decision` 对应 vLLM 观察策略 `vllm-bf16-cpu-fp32-top20-tv-v2`。
  采样 logprob、greedy regret、JSD、尾部质量和遗漏质量沿用 V1。
  对 HCU 返回的 20 个 token，依 ID 提取 CPU 概率，两侧分别用第 21 桶
  表示其余概率。JSD 和总变差 TV 均基于这 21 桶，不能解释为完整词表距离。
  TV 是各桶概率差绝对值之和的一半。取所有生成位置的最大值，观察上限为
  0.02，即任意一组桶的概率总量最多相差两个百分点。这样可以区分极低概率
  候选的相对波动与显著的概率转移。此上限只用于当前固定样本的观察任务。
- 为捕获单个开关路径的低概率候选回归，V2 另将开启、默认组与关闭组按
  token ID 对齐，最大 logprob 偏差不得超过 0.15。只比较前缀仍相同的位置，
  包含首个生成分歧位置。一侧未返回的候选，按该侧第 20 名分数作为上界，
  只计算能确定的最小差距。分歧之后仍逐位置与各自前缀的 CPU FP32 对照。

独立探针在模型采样结束后直接调用 `QuantFP8.forward_cuda`，检查有符号输入
的量化类型、逐行 scale、反量化误差和桥内命中计数增量。三行输入的分布和幅值
各不相同，预期 scale 取该行绝对值最大值除以平台 FP8 上限，再按 Core 的最小
scale 截断。关闭时预期走 Core，开启及当前默认配置
各应命中 LightOp 一次。缺少 LightOp、异常回退或禁用后误调用均会标红。
探针结果与模型调度分列，不能据此推断 BF16 模型或其他后端使用了 FP8。
工作流与飞书复核策略版本、各项最大值和判定。V2 或探针失败、证据缺失、
判定矛盾时标红。仅 V1 超限时卡片为橙色，展示原始 FAIL 与误差。
V2 通过不能视为 V1 通过，也不能据此晋级为阻塞门禁。

### 图回放与请求隔离

`vllm-readiness` 使用五轮请求，单请求 A、混合长度双请求、不同内容的等长单请求 B、
交换两个请求的位置、再次运行 A。核对每轮生成期间的 `CUDAGraph.replay` Python
调用数，eager 应为 0，graph 应大于 0。交换后输出应随请求移动，A 的结果应可复现，
并与 B 有别。两种模式的全部输出必须一致。若运行时改为纯 C++ 回放，需重新核对
计数方式。记录的 Python 入口次数不等于设备 kernel 执行次数。

### 观察值与升级对比

可将 HCU_VLLM_GSM8K_JSONL 指向本地 GSM8K main/test JSONL。沿用
`tests/bench/gsm8k_eval.py` 的前 100 题、原始文本提示、16 路客户端并发、
温度 0 和 512 输出 token 上限，使用 vLLM 的 completions 接口。截断计错并单列，
同时报告无法提取答案的数量、错题索引和题目指纹。缺少 `####` 时按最后一个数字提取，支持千分位。
比较时两侧应同时提供或同时省略 GSM8K。若提供，要求题集相同，100 条逐题状态与计数、错题索引一致。

HCU_VLLM_BASELINE 对应上一次输出根目录。升级前后应固定设备、权重版本、
运行参数和负载；控制器检查模型 ID、路径、config 指纹、设备号和题集，
不校验完整权重内容。长短请求各预热一次、测六次，记录实际 token 数与端到端
墙钟中位数，长度变化时不计算延迟比值。重复前缀可能命中缓存。该指标不代表
TTFT、TPOT 或并发吞吐。比较前会检查两侧 L2 结果、观察错误、8 个算术答案、长短各 6 条采样及中位数。
即使 L2 通过，带有 `observation_error` 的记录也不能用作基线。参考文件缺失、结果不完整或对照条件错误均使可选任务失败。
分数和耗时只留档，不对常规 PR 设阈值。随机权重用于启动、回放和状态隔离验证，不能证明真实模型精度。

### 海光 HCU 上的 0.36 并行回归

在 Adapter 根目录逐条执行。第一、二条使用 gfx936 的模型目录，后两条使用 gfx938 的模型目录。
清单中的相对路径以各自的挂载点为准。每个用例独占相应的卡，结束后再启动下一个。
单独启动服务时使用官方参数即可。CI 会把调度器给出的可用设备列表裁剪到用例所需长度。

```bash
python -m tools.vllm_model_suite pp2 --manifest tests/manifests/vllm_hcu_v036.json --model-root /model --devices 0,1 --out results/pp
python -m tools.vllm_model_suite rust-triton --manifest tests/manifests/vllm_hcu_v036.json --model-root /model --out results/rust
python -m tools.vllm_model_suite triton-mla --manifest tests/manifests/vllm_hcu_v036.json --model-root /llm-models --out results/mla
python -m tools.vllm_model_suite pcp2-ep-mtp3 dcp2-ep-mtp3 --manifest tests/manifests/vllm_hcu_v036.json --model-root /llm-models --devices 0,1 --out results/parallel
python -m tools.vllm_model_suite dcp2-ep-mtp3 --manifest tests/manifests/vllm_hcu_v036.json --model-root /llm-models --devices 0,1 --no-async-scheduling --out results/parallel-sync
```

按 TP × PP × PCP 计算进程数，DCP 复用 TP 组并要求整除。保留上游关于 KV 头、注意力后端和模型的限制。
对照服务日志确认实际层后端、各 rank 和草稿接受量。另行记录 HumanEval 结果，不能用短请求替代。

## 0.36 CI 回归

Step-5 先核对模型仓库版本、分片索引和 SHA-256。W4A8/W8A8 混合权重须区分
路由专家、主干线性层、输出头及保留 BF16 的层。不得根据模型名推断所有层的格式。
单卡 L1.5 的 step5-csa 组固定 57 项上游测试。BF16 和 E4M3FN 的内核结果不代表
E4M3FNUZ 可用，也不代表整模型支持。gfx936 上这些 FP8 数据仅用于算子合成测试，
模型权重用 BF16 或整数，KV 按各后端实际支持范围选择。

单卡 L1.5 清单覆盖官方 KV 容量计算、NUMA、权重守护进程的 rank 映射以及两种总开关下的 AWQ。TP2 启动失败、运行中退出、无响应进程清理使用双卡清单。单卡清单中的两项 preload 测试和 DecodeBenchConnector 混合模型测试读取 Qwen/Qwen3.5-0.8B 配置，其他 DecodeBenchConnector 用例和双卡清单使用 facebook/opt-125m。CI 使用与 L2 一致的模型根目录。离线运行可传入 `--model-root /model --model-root /fixtures`。先按参数顺序搜索挂载点，按组织名/模型名、组织名/模型名/模型名、模型名、模型名/模型名的顺序选择第一个含 config.json 的目录。例如 /model/Qwen3.5-0.8B/Qwen3.5-0.8B 可直接使用。报告 local_models 记录实际选中的相对路径。多挂载点时 root[0] 表示第一个根目录。每个模型的配置和权重分片只取自一个目录。未找到本地配置时仍由上游自行解析。每次只分配对应数量的卡。每组完成后检查 summary.json 中的 items，观察模式退出码不能证明通过。

```bash
python -m pytest -q tests/adapter/test_ci_vllm_*.py
python -m pytest -q tests/adapter/test_vllm_sleep.py
python -m pytest -q tests/adapter/test_model_mutation.py
python -m pytest -q tests/adapter/test_vllm_lifecycle_hooks.py
python -m pytest -q tests/adapter/test_vllm_post_model_load.py
python -m pytest -q tests/adapter/test_vllm_fp4_indexer_default.py
python -m tools.vllm_upstream_gate --up-tree ../vllm-upstream-v036 --model-root /llm-models-2 --out results/l15
python -m tools.vllm_upstream_gate --up-tree ../vllm-upstream-v036 --manifest tests/manifests/vllm_l15_preload_tp2_v036.json --model-root /models --out results/preload-tp2
python -m tools.vllm_model_suite q3-extensible-numa --manifest tests/manifests/vllm_hcu_v036.json --model-root /models --out results/extensible
python -m tools.vllm_model_suite q25-awq --manifest tests/manifests/vllm_hcu_v036.json --model-root /llm-models --out results/awq
```

### 默认并发下的多行采样

在 L2 的 `q25-05b` 和可扩展 KV 的 `q3-8b-auto-extensible` 用例中，
`verify_sampling` 保留 Core 默认并发。按 8、7、6、1、8 条提示分批发送请求，
设置温度 0.6、top-k 20、top-p 0.95 和 seed 0。每条请求生成 32 个 token，
核对返回索引、每条文本、停止原因和整批 token 数。缺失或重复的行均判失败。
响应中的提示数只能证明 API 批量请求，实际图调度宽度须另查图运行记录。

```bash
python -m tools.vllm_model_suite q25-05b --out results/sampling
python -m tools.vllm_model_suite q3-8b-auto-extensible --manifest tests/manifests/vllm_autofit_v036.json --model-root /models --out results/autofit
```

如从其他虚拟环境复制了 CLI，请先检查 `head -n 1 "$(command -v vllm)"`。
指向旧环境的 Python 启动脚本会在加载权重前报错。在当前环境用配套 wheel
重新安装 CLI 后，重跑受影响的用例。

### 同一模型对照 Python 和 Rust 前端

在 `models` 工作流调用时传入 `compare-frontends: true`，或在本地按顺序执行下列命令。需使用包含官方 Rust 前端的 HCU wheel。
测试进程明确选择前端，两次服务依次运行，复用 CI 分配的同一组设备。

```bash
python -m tools.vllm_model_suite --manifest tests/manifests/vllm_frontends_v036.json --model-root /llm-models-2 --compare-frontends --out results/frontends
cat results/frontends/q3-17b-frontend/result.json
```

每个前端都要通过启动、生成、算术和长文本四项检查。结果包含两个前端的实际启动记录、相同模型配置的摘要比对、每题的输入 token 数和回复一致性。自由生成的文字差异单独记录。保留两边的原始响应，模型精度还要另跑 HumanEval。

### 权重量化与 KV 缓存

验证分配以 checkpoint 为准。FP8 权重只在 gfx938 上跑，gfx936、gfx938 均可跑 BF16、整数 W4A8 和 INT8 权重。L2 在启动服务前读取量化配置和 safetensors 头。即使计算类型是 BF16，只要权重为 FP8，参与该用例的每张卡都必须是 gfx938。检测失败时查看 result.json 的 error。

KV 缓存独立选择。gfx928、gfx936 使用 E5M2，gfx92a、gfx938、gfx946 使用 E4M3。只有兼容的 MLA 配置才用 fp8_ds_mla。下列第一条在 gfx936 运行，后两条在 gfx938 运行。0.28.1 cookbook 只供选型，参数按当前 0.36 CLI 验证。

```bash
python -m tools.vllm_model_suite q3-e5m2 --manifest tests/manifests/vllm_fp8_v036.json --model-root /model --out results/e5m2
python -m tools.vllm_model_suite q3-e4m3 --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --out results/e4m3
python -m tools.vllm_model_suite glm53-sparse --manifest tests/manifests/vllm_fp8_v036.json --model-root /llm-models --devices 0,1,2,3 --out results/glm53
```

### vLLM 0.36 模拟负载回归

用于独占的本地测试服务。不要用模拟 KV 或合成接受率生成精度报告。下方固定显存和调度规模是复测条件。服务就绪后，在 Adapter 仓库根目录另开终端运行对应探针。

#### DecodeBenchConnector 模拟填充

```bash
vllm serve /models/Qwen3-8B --host 127.0.0.1 --port 18526 --max-model-len 4096 --max-num-seqs 8 --cudagraph-metrics --kv-cache-memory-bytes 2147483648 --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"fill_mean":0.015,"fill_std":0.0}}'
```

```bash
python -m tools.vllm_simulation_probe fill --port 18526 --out results/fill.json
```

三条不同的 257 token 输入，检查增量中外部 KV 为 768、本地计算为 3、本地前缀命中为 0。重复使用完全相同的输入会命中本地前缀，因此探针每次更换 token。

#### 固定 MTP3 接受率

```bash
vllm serve /llm-models/ZhipuAI/GLM-4.7-Flash --host 127.0.0.1 --port 18527 --max-model-len 4096 --max-num-seqs 8 --cudagraph-metrics --kv-cache-memory-bytes 4294967296 --attention-backend TRITON_MLA --speculative-config '{"method":"mtp","num_speculative_tokens":3,"rejection_sample_method":"synthetic","synthetic_acceptance_rates":[1.0,1.0,0.0]}'
```

```bash
python -m tools.vllm_simulation_probe mtp3 --port 18527 --out results/mtp3.json
```

每个请求固定生成 97 个 token。三个位置的无条件概率依次为 1、1、0。三条请求预期产生 96 轮提议、288 个草稿 token 并接受 192 个，按位置为 96、96、0。指定目标平均接受长度时，可以把 synthetic_acceptance_rates 换成 synthetic_acceptance_length。两项互斥，长度包含每轮的额外 token。

#### DP 空闲 rank 和不均匀预填充

```bash
vllm serve /llm-models/ZhipuAI/GLM-4.7-Flash --host 127.0.0.1 --port 18528 -dp 2 --enable-expert-parallel --all2all-backend deepep_low_latency --enable-dbo --max-num-batched-tokens 256 --max-model-len 4096 --max-num-seqs 8 --kv-cache-memory-bytes 4294967296 --attention-backend TRITON_MLA --cudagraph-metrics
```

先单发 1537 token，再并发 257、1025、2049 token 三个请求，各生成 24 token。检查两名 EP worker、DeepEPLLPrepareAndFinalize、请求结果和 /health。这个测试与 DecodeBenchConnector 模拟填充分别记录。

## 双节点 PD 启动前核对权重

在两个推理容器里进入 Adapter 仓库。将 `MODEL` 指向该端实际加载的目录。
检查结果应写到权重目录以外。下列路径以 DeepSeek-V4.1-Flash 的整数权重为例。

P 端执行

```bash
MODEL=/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8
python -m tools.vllm_pd_checkpoint scan "$MODEL" > /tmp/p.json
```

D 端执行

```bash
MODEL=/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8
python -m tools.vllm_pd_checkpoint scan "$MODEL" > /tmp/d.json
```

将两份结果收集到同一台机器的 `/tmp`，在 Adapter 仓库执行

```bash
python -m tools.vllm_pd_checkpoint compare /tmp/p.json /tmp/d.json
```

检查失败时先排查挂载点、量化配置、分词器和分片索引。比如两份 W4A8 的
`wo_a`、Markov head 或 `lm_head` 可能分别采用 BF16 和 INT8。
默认模式校验资产和张量布局，无法检测等长权重值变化。独立副本要在两端
都加 `scan --full "$MODEL"` 或核对可信的逐分片 SHA-256。完整模式对所有
文件流式读取两遍以检查扫描期间的变化，避免与加载计时重叠。CPU CI 运行
`tests/adapter/test_ci_vllm_pd_checkpoint.py`，不需要模型和 HCU。

## vLLM 0.36 权重加载和升级验证

- 日常使用官方 `vllm serve /models/Qwen3-8B`。不要默认加加载参数、平台选择变量或可见卡掩码。CI 仅在隔离并发作业时指定分配的卡。按实际挂载点确认文件系统，不能根据目录名或卡型猜测。
- 对同一个 checkpoint、精度、TP、图模式和 KV 预算轮换四组。默认不传参数，多线程只传 `--model-loader-extra-config '{"enable_multithread_load":true}'`，预取只传 `--safetensors-load-strategy prefetch`，顺序读只传 `--safetensors-load-strategy eager`。多线程默认 8 个线程，受分片数限制。禁止与 prefetch 或 eager 组合。加载 eager 不关闭图，不能换成 `--enforce-eager`。
- 本地 NVMe 保留默认。两台机器 Qwen3-8B 的 8 线程比预取快 0.01–0.72 秒，35B MoE 换卡后排序会反转。ParaStor 上 8B 预取约 137–140 秒，多线程约 140–185 秒，主机内存足够时优先试顺序读（11–17 秒）。按并发 rank、同时启动实例和最大分片预留主机内存。更换文件系统、存储负载、分片或版本后重测。
- 区分权重读取、模型初始化、编译、就绪和第一条有效回复。记录实际命中日志、缓存冷热和 HumanEval 32 逐题差异，不能相加重叠阶段或把预取线程耗时当权重耗时。单次最快不改变全局默认。新策略必须通过同一批功能和精度检查。
- 同配置复用一个服务完成健康检查、短长请求、图回放和精度。不同配置同时占用独立空闲卡，避免共享盘被并发读取压满。多轮同权重且显存充足可复用官方 `vllm preload` 和 `--load-format ipc_cache`。校验命中、禁用静默回退、单列守护进程初始化时间，结束时只回收本作业的服务、守护进程和私有缓存。

使用配套已安装包在 gfx938 复测。每条命令独立运行，gfx936 改用 `q3-e5m2` 和实际模型根目录。先确认卡空闲。

```bash
python -m tools.vllm_model_suite --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0 --weight-loading default --out results/io-default q3-e4m3
python -m tools.vllm_model_suite --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0 --weight-loading multithread --out results/io-multithread q3-e4m3
python -m tools.vllm_model_suite --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0 --weight-loading prefetch --out results/io-prefetch q3-e4m3
python -m tools.vllm_model_suite --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0 --weight-loading eager --out results/io-eager q3-e4m3
```

可复用工作流的 models 任务接收 `weight-loading`。单条清单可填 `weight_loading` 和 `linear_backend`。命令行优先于清单。缺省保持 Core 的选择。检查 `result.json` 的 `startup` 对象。就绪计时从启动服务到健康与模型名验证通过，失败或没有日志的阶段保留 null。多 rank 取已记录的最慢值，`observed` 为空时需核对日志，不能据此确认命中。
