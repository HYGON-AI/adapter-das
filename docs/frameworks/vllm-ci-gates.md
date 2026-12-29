# vLLM L1.5 上游门禁与 L2 模型验收

入口全部归 Adapter，不修改 Core、Plugin 或上游测试。L1 宿主契约、L1.5 组件数值、L2 真实模型分别留证。

工作流从仓库变量 `HCU_VLLM_MODEL_ROOT` 读取模型根目录，未配置时使用
`/public/opendas/DL_DATA/llm-models`。例如目录为 `/model/qwen3/Qwen3-32B`
时填写 `/model`。L1.5、L2、并行、PP+MTP、数值和观测任务共用此设置。
Mooncake 仍通过独立参数指定具体模型。无需给 `vllm serve` 添加这个变量。

### 同步流水线逐 token 验收

0.36 的同步 PP 在采样结果到达前可能已收到草稿，导致只含草稿的行进入解码。
参考上游 [#52179](https://github.com/vllm-project/vllm/pull/52179)
和 [#72920](https://github.com/vllm-project/vllm/pull/72920)。
Adapter 仅在同步 PP、多级流水线、普通生成、未指定调度器且总开关启用时
选择 SyncPPScheduler。Core 完成分块判定后，只将本轮需要采样的请求推迟到
结果返回的步数，其他请求仍可进入流水线。保留 Core 的更晚截止步。

在装好配套 wheel 的 Adapter 根目录，用两张空闲 HCU 运行以下命令。
每次使用新输出目录。通用清单用 `"kv_cache_dtype": "fp8"`，运行器先按本轮
设备掩码核对每个 rank，再按 Adapter 的 `FP8_KV_DTYPE` 生成明确的服务参数。
gfx928 和 gfx936 用 E5M2，gfx92a、gfx938 和 gfx946 用 E4M3。查看 result.json
中的 architectures、requested_kv_cache_dtype、kv_cache_dtype 和实际命令。
专用格式用例保持原格式，分配卡型不兼容时在启动前失败。FP8 权重仍限 gfx938。
跨架构的自动长度回归用 `vllm_fp8_v036.json` 中的 `q3-fp8`。默认选择排除
`explicit_only` 用例。按名字运行 `q3-e4m3` 或 `q3-e5m2` 可检验指定格式。
在 summary.json 中核对 placements 和 unselected_explicit，未选中的用例不计通过。
Python/Rust 或 eager/默认图对照的设备、卡型和 KV 配置都要一致。

```bash
python -m tools.vllm_pp_relay --pp 2 --out results/pp-check/relay.json
python -m tools.vllm_model_suite --devices 0,1 --model-root /llm-models \
  --manifest tests/manifests/vllm_hcu_v036.json --out results/pp-check/sync \
  --compare-graphs --no-async-scheduling pp2-mtp3
python -m tools.vllm_model_suite --devices 0,1 --model-root /llm-models \
  --manifest tests/manifests/vllm_hcu_v036.json --out results/pp-check/default \
  --compare-graphs pp2-mtp3
```

如果默认图和 eager 的补全不同，可保持权重、KV、调度和设备不变，单独对照编译后端。

```bash
python -m tools.vllm_model_suite --devices 0,1 --model-root /llm-models \
  --manifest tests/manifests/vllm_hcu_v036.json --out results/pp-check/compiler \
  --compare-graphs --no-async-scheduling --compilation-config '{"backend":"eager"}' pp2-mtp3
```

基线 `eager/` 使用 `--enforce-eager`。诊断侧 `graph-eager/` 保留图模式，
从引擎初始化日志确认编译后端，并照常检查图执行次数和逐字符一致性。
也可显式指定 `inductor`，输出到 `graph-inductor/`。两种结果均单独标记，
不能替代 `default/` 的验收。不要为消除差异调整全局默认值。

若首个分歧位置出现多个候选同分，可沿用数值测试支持的官方
`--hf-overrides`，只调整输出头。以下命令保留 BF16 主体和默认编译后端。

```bash
python -m tools.vllm_model_suite --devices 0,1 --model-root /llm-models \
  --manifest tests/manifests/vllm_hcu_v036.json --out results/pp-check/head \
  --compare-graphs --no-async-scheduling --hf-overrides '{"head_dtype":"float32"}' pp2-mtp3
```

两次启动都接收同一设置，结果分别存放在 `eager-head-float32/` 和
`graph-head-float32/`。也支持 `head_dtype=model`。该参数与编译后端诊断互斥，
必须显式传入，不能写入清单默认值。保留默认结果和本轮结果，分别报告。
对比补全时可以额外采集 `logprobs=5` 辅助定位，但仍按原始补全判定 G5。

若开启思考后 G2、G3 或 G4 失败，检查 `result.json` 的 `errors`。
截断会记录 `finish_reason=length` 和服务返回的 `completion_tokens`，
缺失或非法计数显示为 `unknown`。保留原始判定，用相同模型和请求仅改变
`max_tokens` 复现。失败原因不附带正文或思考过程。

`parallel` 工作流在 TP2 和 EP2 后检查采样回传。普通作业运行 PP2。
夜测预检三张卡，TP2 和 EP2 只用前两张，再在三张卡上运行以下命令。

```bash
python -m tools.vllm_pp_relay --pp 3 --out results/pp-check/relay3.json
```

在 gfx936 的同组设备上显式选用上游同步调度器时，单请求返回
`12 7 19 14 26 21 33 28`，混合批次仍全部正确。启用兼容调度后，
单请求恢复为 `12 19 26 33 40 47 54 61`。夜测拒绝用 PP2 报告代替 PP3。
工作流将本轮深度和 token 写到 `workflow-summary.json` 的 `relay`。
夜测通知再次校验全部 40 个整数，缺失或不匹配时不会显示通过。

检查临时构造 BF16 Llama 权重，
用残差保留输入，令词表中每个 ID 的后继为 `(id + 7) % 128`。先发单请求，
再发长度 1、67、12、80 的混合批次，预填充预算每步 64。五个请求各生成八个
token，汇总时逐项重算。缺文件、次序错、返回不全或进程失败都判失败。
这个 eager 检查只覆盖 token 传递。真实模型还要核对 MTP 计数、图调度和
完整补全。仅首个数字相同仍按 G5 失败处理。

### EvalScope 的 DP 引擎覆盖

在独占评测窗口内，预热结束且指标刷新后保存两端的 `/metrics` 快照。执行
HumanEval 前 32 题，待服务空闲且指标刷新后再保存一次。下例适用于
DeepSeek V4.1 Flash 的 PCP8 + Layer Split 与 DP8 + DSpark5 组合。这个严格用例
预期每题 8 次独立提交。其他连接器按实际传输协议设置，不能从 DP 数推导。
在评分前后分别将同一份 D 端完整服务日志复制到 `graph.before` 和 `graph.after`。
日志要含启动时的 worker 与缓存组记录。下例要求在评分期间实际使用两种图。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$SERVED_MODEL" \
  --minimum-passed 32 --require-thinking --require-reasoning-content \
  --mooncake-metrics "$RUN/p.before" "$RUN/p.after" "$RUN/d.before" "$RUN/d.after" \
  --transfers-per-task 8 --draft-width 5 --expected-decode-engines 8 \
  --require-active-decode-engines \
  --graph-logs "$RUN/graph.before" "$RUN/graph.after" \
  --expected-graph-mode FULL_AND_PIECEWISE --verify-chat-window --verify-dspark-receipts \
  --rdma-rx-counters "$RUN/rdma.before" "$RUN/rdma.after" \
  --rdma-tx-counters "$RUN/tx.before" "$RUN/tx.after"
```

P 端的传输计数按提交批次统计。D 端按请求核对独立回执、工作进程、草稿组与字节数。
同一批可包含多个请求，两种计数需要分别保留。若提交次数不足，即使 32 题完成，
该窗口也不通过严格验收。用下列命令单独诊断 D 端，汇总结果不含请求 ID。

```bash
python - "$RUN/graph.before" "$RUN/graph.after" <<'PY'
import json
import sys
from pathlib import Path
from tools.vllm_mooncake_probe import dspark_receipt_window

before, after = (Path(p).read_text(encoding="utf-8", errors="replace") for p in sys.argv[1:])
print(json.dumps(dspark_receipt_window(
    before, after, expected_requests=32, expected_decode_engines=8
), indent=2))
PY
```

同一台 D 机器同一 HCA 端口的 `port_rcv_data` 原始整数分别保存在
`rdma.before` 和 `rdma.after`。P 端对应端口的 `port_xmit_data` 保存为
`tx.before` 和 `tx.after`。四个文件应来自同一窗口，分别在评测前后采样。
例如，P 端执行以下命令，D 端另取接收快照。两个端口名须按连接器实际选卡修改。

```bash
# 评测前，在 P 端执行
cat /sys/class/infiniband/mlx5_6/ports/1/counters/port_xmit_data >"$RUN/tx.before"
# 评测前，在 D 端执行
cat /sys/class/infiniband/mlx5_1/ports/1/counters/port_rcv_data >"$RUN/rdma.before"

# 评测结束、两端均空闲后，在 P 端执行
cat /sys/class/infiniband/mlx5_6/ports/1/counters/port_xmit_data >"$RUN/tx.after"
# 在 D 端执行
cat /sys/class/infiniband/mlx5_1/ports/1/counters/port_rcv_data >"$RUN/rdma.after"
```

把四个文件放到分析端的 `$RUN`。两端都按每单位 4 字节计算，分别要求
增量覆盖传输量。端口计数包含协议和其他流量，允许两个增量不同。旧报告仅有
接收快照时可省略 TX 参数，只产出 `rdma`，不计为双端覆盖。

使用 `--graph-logs` 时，`graphs.batches` 按模式、实际 token 和补齐后 token
汇总当前窗口内的调度次数。严格图检查不满足时仍输出 JSON 并返回非零。
不要合并探针与正式评测窗口，也不要因解码仅出现 FULL 而更改验收模式。

单服务验证改用 `--speculative-metrics`
指定两份 D 快照，并移除 Mooncake、传输次数和 RDMA 参数。检查
`decode_activity` 的逐引擎增量。草稿接受数可以为零，草稿数必须增加。
Mooncake 还要求每个 D 引擎消费外部 KV。单次回执允许其他引擎空闲，
沿用 `--expected-decode-engines` 单独核对上报的引擎集合。

### GLM-5.3-Flash 的前端对照

GLM-5.3-Flash 的模板即使收到 `enable_thinking=false` 也会产生思考段。
清单中的 `reasoning_parser` 会传给官方 `--reasoning-parser` 参数并开启思考。
检查响应中思考和最终答案确实分开，G3 仍要求最终答案精确匹配。保留
引擎 dtype、前端和请求计数，落盘前移除独立的思考文本。
该模型的多模态预处理依赖 Rust。对照测试中的 Python 进程按上游要求将
图片和视频上限设为零。两端对比相同的文本请求，Rust 保留其默认多模态能力。

```bash
python -m tools.vllm_model_suite glm53-sparse --manifest tests/manifests/vllm_fp8_v036.json --devices 0,1,2,3 --model-root /llm-models --compare-frontends --out results/glm53
```

### 在本地复现 CPU 作业

从仓库根目录运行，使用独立的测试虚拟环境，依赖与
`.github/workflows/adapter-cpu.yml` 一致。Node.js 用于执行配置界面实际导出的
JavaScript，核对 emu、aiter 和 triton 三种 paged MQA 配置能否被 Python 重新加载。

```bash
node --version
python -m tools.cpu_contracts check
python -m tools.cpu_contracts run --workers 4 --junit cpu-results.xml
```

`run` 以测试子进程的环境检查 Adapter 导入路径。已安装 wheel 的 `.pth`
可能在进入仓库前加载旧包。遇到路径冲突，在不含已安装 Adapter 的虚拟环境中重跑。
测试进程会清除 `PYTHONPATH`。不要卸载运行推理服务所需的包。
LightOp INT8 的模拟测试运行在 CPU，真实量化内核与图执行仍需 HCU 验证。

### 追踪 CPU 作业跳过的用例

从 Adapter CPU 的 `adapter-cpu-results` 制品中取出 `cpu-results.xml`、
`cpu-skips.json` 和 `cpu-checkout.txt`。PR 的测试合并提交可能与分支提交
不同。用下列命令确认补测仓库的 tree 与 `cpu-checkout.txt` 的 tree 一致。
若不一致，先记录差异，分别保留两版结果。

```bash
git rev-parse 'HEAD^{tree}'
cat cpu-checkout.txt
python -m tools.cpu_contracts skips --junit cpu-results.xml --out baseline.json
```

在已安装本地 Triton、DTK 和 Plugin 的 HCU 容器内，先用单独的终端跑 CPU
补测。清空可见卡只用于这些 CPU 进程。下列 GLM 用例需要完整的 0.36 Core
仓库，示例路径为与 Adapter 同级的 `vllm` 目录。

```bash
export HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export HCU_ADAPTER_HOST=none
TRITON_INTERPRET=1 python -m pytest -q tests/kernels/test_mla_selectors.py -k cpu --junitxml=mla.xml
TRITON_INTERPRET=1 python -m pytest -q tests/kernels/test_mori_ep.py -k TestMoriPrefillRoutes --junitxml=mori.xml
python -m pytest -q tests/adapter/test_int8_capture_token_lifetime.py tests/adapter/test_extension_public_api.py --junitxml=cross.xml
VLLM_TARGET_ROOT="$PWD/../vllm" python -m pytest -q tests/adapter/test_glm_flashmla_cpu.py --junitxml=glm.xml
```

逐个确认退出码为零，保留原始 JUnit，执行以下命令。完整的测试类名、方法名
和参数标识必须一致。多次通过同一个用例只计一次。解释器验证不能补齐
HCU 数值或图回放证据，补测结果也不会改写初始的 CPU 统计。

```bash
python -m tools.cpu_contracts skips --junit cpu-results.xml --out rechecks.json --recheck mla=mla.xml --recheck mori=mori.xml --recheck dtk_plugin=cross.xml --recheck core=glm.xml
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
含扩展发现测试的 L1 分片在探测设备前校验安装元数据。请使用只安装 Core 与 Adapter
的独立环境，保留唯一的 `hcu_adapter` 通用入口，并让 `hcu_adapter.extensions` 为空。
发现额外入口时根据报错切换环境，保留带 Plugin 的集成环境。修改 `VLLM_PLUGINS`
无法清除已安装入口。清单查询和 `--summary` 不依赖这项预检。

LightOp C4 在 gfx938 上执行四组 FP8 数值、输出所有权和 Graph 回放验证。
gfx928、gfx92a、gfx936 和 gfx946 以合法的张量描述验证原生入口确实拒绝未适配卡型，
不运行 FP8 模型。拒绝验证单列，不能计作数值或 Graph 验收。未知卡型直接报错。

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
`tests/adapter/test_vllm_expert_replay.py` 在 gfx936 和 gfx938 上使用 vLLM 0.36.0，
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

## 可选的单卡、双卡和四卡验收

在 `HCU MR CI (K8s)` 选择 workflow_dispatch 的对应 lane，可指定 PR 编号。
由公共 build 生成配套 wheel，验证任务按 build 输出的提交和 Git 树检出，
复用 vLLM 安装流程核验包来源及版本互锁。仅跑 vLLM 时无需解析 SGLang tag。
双卡通信在四卡池显式使用 0,1，模型就绪、小模型观察和数值对照各申请单卡。
PR 的 vLLM 验证要求 L0 和构建检出相同提交。若两次检出之间 PR 有更新，任务会报错，需基于新提交重新运行。
下列双卡 G5 和四卡 PP 任务仅在手动选择时运行，常规 PR 标签和夜测范围保持不变。

### 双卡默认图模式与 eager 的逐 token 对照

在 `HCU MR CI (K8s)` 的 `Run workflow` 中，选择已包含两条 G5 入口及配套工作流的分支。
`pr-number` 只指定 L0 和构建要检出的 PR 合并提交，无法为旧工作流添加选项。
下表两项各运行一次。每项在同一对卡上依次跑两个用例，每个用例先跑 eager，再跑 Core 默认图模式。

| lane | 模型目录 | 两个必测用例 | KV |
|---|---|---|---|
| `vllm-g5-gfx936` | `Qwen3-8B-Channel-INT8-w8a8` | Python 的 FLASH_ATTN 和 TRITON_ATTN | E5M2 |
| `vllm-g5-gfx938` | `GLM-4.7-Flash` | Python 和 Rust 的 FLASHMLA，BF16 权重，EP 和 MTP3 | E4M3 |

两个默认图任务在 `ci/vllm_extended.sh` 中清除运行器继承的 `VLLM_BATCH_INVARIANT`
和 `FA_BATCH_INVARIANCE_ENABLE`。批次不变模式在独立进程用
`VLLM_BATCH_INVARIANT=1 python -m tools.vllm_batch_probe "$MODEL" --tensor-parallel-size 2 --out batch.json`
验证。请预先分配两张可见卡，并将 `MODEL` 设为本地权重目录。
同一执行模式内混批一致，不能替代默认图与 eager 的逐 token 对照。

`--compare-graphs` 在 `summary.json` 的 `graph_policies` 中按模型和启动目录
汇总引擎日志中的策略。对比 `eager`、`default` 或单独诊断的 `graph-eager`
时，除编译后端外还要检查 `ir_enable_torch_wrap`、`custom_ops` 和
`ir_op_priority`。切换后端可以改变这几项的默认值。未记录的字段表示未能
从日志确认。策略仅用于定位差异，不能证明某一层实际执行的内核，也不改变 G5。

gfx936 的 FLASH_ATTN 用例还需核对图侧的 RMSNorm 和 SiLU 配置。
vLLM 0.36 的 LightOp INT8 桥接生效时，如果所有 Linear 组使用对称逐通道 INT8
权重和逐 token 动态 INT8 激活，且配置为 BF16、SiLU、E5M2 与 Inductor，
Adapter 在平台默认值阶段选择官方 `vllm_c` RMSNorm、残差 RMSNorm 及
`+silu_and_mul`。检查生成前写入的引擎配置，确认仍然捕获 FULL 和 PIECEWISE。
保留官方回退顺序、用户指定的 RMS 或 SiLU 策略。关闭 `VLLM_HCU_USE_CUSTOM_OPS`、
LightOp INT8 或其图路径时不应用此选择。TRITON_ATTN、后端留空和 MLA 保留上游策略。
两个后端独立计算 G5，即使一个通过也不能替另一个放行。

- **设备与模型**　用仓库变量 `HCU_VLLM_KV_RUNNERS` 的同名键指定双卡或多卡 runner。
  未指定时沿用四卡池，仅使用预留的 0、1 卡。两类 runner 在容器内沿用同一个
  `HCU_VLLM_MODEL_ROOT`，按上表的目录名将各自的模型挂载到该路径下。
  L1.5、普通 L2 和 Preload 等任务也读取该变量，避免为单次 G5 修改仓库共用根目录。
- **镜像与构建**　手动 G5 的构建和验收共用 `HCU_VLLM_CI_IMAGE`，留空时沿用
  `ci/ci_docker_image`。L0 在 `ubuntu-latest` 上独立运行。建议用受信镜像的
  `@sha256:<摘要>` 固定版本，预装 vLLM 和 hcu-vllm-das-plugin 0.36.0，保留镜像摘要和
  Plugin 提交的对应记录。加载前会校验版本号和卡型，同一版本号可对应不同的 Plugin 构建。
  镜像要提供 HIP PyTorch、`hipcc` 和 DTK 版本信息（`DAS_DTK_TAG`、`DTK_VERSION`
  或 `DTK_VER`）。无卡构建时设置覆盖目标架构的 `AMDGPU_TARGETS`。构建和验收 runner
  通过 `/ci_public/adapter-das/hcu-wheel-staging` 共享本次 wheel。

在已安装配套 wheel 的容器中，从 Adapter 仓库根目录执行对应的一条命令。
示例中的模型根目录只对当前命令生效。确认两张卡已分配且空闲，每次使用新的输出目录。

```bash
HCU_GPU_IDS=0,1 HCU_VLLM_MODEL_ROOT=/model OUTPUT_DIR=results/g5-936 bash ci/vllm_extended.sh vllm-g5-gfx936

HCU_GPU_IDS=0,1 HCU_VLLM_MODEL_ROOT=/models OUTPUT_DIR=results/g5-938 bash ci/vllm_extended.sh vllm-g5-gfx938
```

`g5.json` 给出两个用例的结论。`plugin_python` 记录当前可导入的 Plugin Python 文件数和
汇总摘要，逐文件 SHA256 见 `paired/plugin-python.json`。加载前和完成后核对源文件一致，
汇总阶段重算摘要。对照交付包时仍须核对 wheel 或镜像摘要，Python 文件无法覆盖本地动态库。
汇总步骤会重读 `paired/<用例>/{eager,default}/` 中的
`server.log` 和 `result.json`，核对本次服务名、版本、权重、实际注意力层、KV、
前端、采样和图调度。GLM 还要求 MTP3 有实际接受量。两次短输入均须有原始请求和
重放回执。即使服务都成功，空格、标点或 token 切分有差异也会判失败。
top-5 候选及对数概率差异用于定位。HumanEval 32 仍需独立评测。

查找某次短请求的补齐长度时，先看 `default/result.json` 中的
`probe_graph_window.batches`。这是两条原始短请求共用的时间段。每行的 `tokens`
是调度前的实际长度，`padded` 是调度时的补齐长度，`count` 是相同批次形状的次数。
同长度的两条请求不能靠汇总行区分先后。请保留原始字节格式的 `server.log`。
汇总按 `[start_byte, end_byte)` 重新解析日志，验证 SHA256、统计来源、实际双图，
并检查 PIECEWISE 的未补齐长度及次数与原请求回执一一匹配。

Python 在两次取样前各等一个 Core 日志周期再加一秒，默认共增加约 22 秒。
Rust 从输出 rank 直接记录每个批次。两者都先截取窗口再重放 logprobs。
全服务的 `graphs` 仍单独核对，预热、采样和事后重放的统计均不能补足短请求窗口。
旧记录缺少窗口时保留原文件，使用新目录重跑。

定位 RMSNorm 时用独立目录分别运行下列命令。比较 `runtime.observed_config` 中的
编译后端、模式、custom_ops 和 IR 优先级。它们记录启动配置，不能证明某一层的实际算子。

```bash
python -m tools.vllm_model_suite glm47-fp8-tp2 --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0,1 --out results/glm-rms --compare-graphs --probe-logprobs --kernel-config '{"ir_op_priority":{"rms_norm":["vllm_c"]}}'

python -m tools.vllm_model_suite glm47-fp8-tp2 --manifest tests/manifests/vllm_fp8_v036.json --model-root /models --devices 0,1 --out results/glm-fused --compare-graphs --probe-logprobs --kernel-config '{"ir_op_priority":{"fused_add_rms_norm":["vllm_c"]}}'
```

### 四卡 PP2 + TP2 + EP + MTP3

在 Actions 的 `HCU MR CI (K8s)` 选择 `Run workflow`，选定包含此工作流的分支，
按需填写 PR 编号，再将 `lane` 设为下表中的一项。一次只测一种权重。

| lane | 模型根目录下的子目录 | 权重限制 |
|---|---|---|
| `vllm-pp-mtp-bf16` | `Qwen3.6-35B-A3B` | gfx936、gfx938 可用 |
| `vllm-pp-mtp-fp8` | `Qwen3.6-35B-A3B-Channel-fp8` | 仅 gfx938。L2 检查权重元数据和分片头，发现 FP8 时逐卡检查实际架构，混合卡型或 gfx936 在启动前失败 |
| `vllm-pp-mtp-w4a8` | `Qwen3.6-35B-A3B-W4A8` | compressed-tensors，INT4 权重与 INT8 激活，专家权重打包为 I32 |
| `vllm-pp-mtp-slimquant` | `Qwen3.6-35B-A3B-W4A8-slimquant-dtk2610` | slimquant_w4a8，专家权重存储为 I8 |

每个选项默认使用 Python，名称后加 `-rust` 可验证 Rust。两次启动均检查实际前端、
BF16 计算类型、量化配置与专家分片头。FP8 权重限制独立于 KV 缓存格式。
默认沿用 L2 的 `/public/opendas/DL_DATA/llm-models`。如有不同，将 Actions 仓库变量
`HCU_VLLM_MODEL_ROOT` 设为对应子目录的父目录，如 `/models` 或 `/llm-models-qua`。
工作流在四卡池预留 0–3，复用 `tests/manifests/vllm_pp_mtp_v036.json`，
用 `--compare-graphs` 顺序执行 eager 和默认图模式。两次启动均要求 G1–G4、两个 PP
阶段和预热后 G2–G4 窗口内的 MTP3 草稿、接受总数与逐位置增量通过。
G5 要求默认图模式实际分派 FULL 和 PIECEWISE，并核对两次短输入响应。
Python 读取 API 进程的统计表。Rust 默认图任务自动追加
`--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker`，
仅统计输出 rank 完成的 batch。服务正常启动或仅完成图捕获均不能通过 G5。
两次启动还要通过 `tools` 检查。用清单中的 Qwen3.6-35B-A3B 通用思考参数，
分别请求普通和流式自动工具调用。每次都要求思考用量有效、生成一次工具起始标记、
解析一次正确调用。起始标记 ID 来自当前权重的 `tokenizer.json`。
只记录计数和检查结果，不输出 token 序列、思考文本或函数参数。
工具请求安排在图和 MTP 计量窗口之后，避免将工具流量计入已有指标。
在任务附件的 `workflow-summary.json` 和对应模型的 `eager/result.json`、
`default/result.json` 查看结果。这是 L2 冒烟测试，HumanEval 32 题精度需独立验收。

### 本机复测

也可在已准备好 vLLM、DTK、Adapter 和 native wheel 的环境执行脚本。使用调度器
实际预留的物理卡号，输出目录必须是新目录。执行前检查设备，禁止自动换卡。
各任务只读取本地资源，结果与日志保存到本次输出目录。已安装的 native wheel
须与待测 checkout 配套，Python 源码从当前 checkout 导入。

| suite | 所需设备 | 验收内容 |
| --- | --- | --- |
| `vllm-preload` | 同节点两卡 | 让两个 TP2 服务依次复用同一份 Qwen3-8B 权重，核对逐卡零拷贝映射和短答 |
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
HCU_GPU_IDS=0,1,2,3 HCU_VLLM_MODEL_ROOT=/models OUTPUT_DIR=results/pp-bf16 bash ci/vllm_extended.sh vllm-pp-mtp-bf16
# 仅在四卡均为 gfx938 时执行
HCU_GPU_IDS=0,1,2,3 HCU_VLLM_MODEL_ROOT=/models OUTPUT_DIR=results/pp-fp8 bash ci/vllm_extended.sh vllm-pp-mtp-fp8

HCU_GPU_IDS=0,1,2,3 HCU_VLLM_MODEL_ROOT=/llm-models-qua OUTPUT_DIR=results/pp-w4a8 bash ci/vllm_extended.sh vllm-pp-mtp-w4a8

HCU_GPU_IDS=4,5,6,7 HCU_VLLM_MODEL_ROOT=/llm-models-qua OUTPUT_DIR=results/pp-slimquant-rust bash ci/vllm_extended.sh vllm-pp-mtp-slimquant-rust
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

PR 使用单卡 L1.5。夜测使用四卡，前两卡各跑一部分单卡清单，后两卡同时跑 TP2 预加载。
同一个用例的默认实现和关闭优化后的对照在同一张卡上顺序执行。复现时使用调度器
实际分配的卡号和空闲设备，已有的可见卡设置须与 `--devices` 一致。以下命令从仓库根目录运行。

```bash
python -m pip install --no-deps tblib
python -m tools.vllm_upstream_matrix --devices 0,1,2,3 --up-tree ../vllm-upstream-v036 --model-root /models --out results/nightly-036
cat results/nightly-036/summary.json
```

每次复测更换输出目录。顶层 `summary.json` 记录实际设备、通过的执行次数和去重节点数。
清单缺项、设备重复、环境不一致、回退开关错误、跳过或失败都不能通过夜测。
各分片目录保留上游 pytest 的原始结果。定位时可按下方单卡或双卡命令独立复现。

### TP2 预加载的 CPU 绑定与超时排查

夜测只对最后两张卡的预加载进程组使用 `taskset`。矩阵根据 `rocm-smi --showbus`
中的物理卡号定位 PCI 设备，从 Linux 的 `local_cpus` 读取各卡附近的 CPU。
每张卡先与进程允许的 CPU 取交集，再合并两组结果。单卡分片保持原有绑定。
当工具或拓扑缺失、卡号映射不唯一，或任一卡没有可用的本地 CPU 时，进程沿用原有绑定。
顶层 `preload_cpu_affinity` 记录十六进制掩码或 `inherit` 及原因。

若报告显示超时，先查 `tp2/preload-tp2.xml` 中的启动失败、运行中退出和无响应同伴
三个用例。保留上游的 30 秒等待时间，区分子进程退出和启动器自身的清理时间。
独立运行下方双卡命令时会继承当前 CPU 绑定。比较矩阵变更前后结果时，应保持物理卡号、
分片数、模型目录和安装包一致。服务启动命令无需增加绑核参数。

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

### 在两个 TP2 服务之间复用预加载权重

上游 L1.5 双卡清单检查异常退出与同组清理。另在 `pr-hcu-test.yml` 手动选择
`vllm-preload`，验证真实权重映射。该任务在四卡运行器上只用 0、1 两张预留卡。
模型路径为 `$HCU_VLLM_MODEL_ROOT/Qwen3-8B`，此任务未配置根目录时使用 `/models`。
使用配套的 Core、Adapter 和 Plugin 安装包，确认两张卡空闲，并给守护进程和一个
服务的 KV、图缓存留足显存。已有的 HIP、CUDA 可见卡列表应与分配顺序一致。

在 Adapter 仓库根目录执行以下命令可直接复测。每次指定新的输出目录。

```bash
python -m tools.vllm_preload_reuse --devices 0,1 --model /models/Qwen3-8B --out results/preload-pair
cat results/preload-pair/summary.json
```

使用手动 CI 同一入口复测时，控制器把预检标记留在外层，单独创建空的 `reuse` 子目录。

```bash
HCU_GPU_IDS=0,1 OUTPUT_DIR=results/vllm-preload bash ci/vllm_extended.sh vllm-preload
cat results/vllm-preload/reuse/summary.json
```

一次 `vllm preload` 读取 BF16 权重，依次启动和停止两个独立的
`vllm serve --load-format ipc_cache` 进程。两轮都用相同的私有套接字目录，并在
`--model-loader-extra-config` 中设置 `"fallback":false`。完整启动命令在各进程的
`command` 字段。按以下证据验收。

- `daemon.log` 中两个 rank 都监听各自设备 UUID 对应的套接字。守护进程在两轮请求
  与客户端退出后均保持健康，套接字标识不变。
- `client1.log`、`client2.log` 分别含 TP0 与 TP1 的 `via zero-copy sharing` 记录。
  两轮 worker 进程独立，同一 rank 的张量数相等，短算术回答正确且一致。
- Actions 在 `results/vllm-preload/workflow-summary.json` 写入复核结果。缺少日志、
  回退到磁盘、进程异常或汇总与日志不符均判失败。此项只验证权重复用与短答，
  模型精度和双图调度另按对应门槛验收。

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

### 旧 FP8 检查点的比例因子索引

默认扫描会拒绝 `weight_map` 与真实分片头不一致的模型。仅当旧索引写作
`.scale`，同一分片内的实际张量名为 `.weight_scale_inv`，且其余键、分片和
声明的字节数完全匹配时，才可显式导出新索引。张量名及数据以分片头为准，
工具不做数值转换。重复张量、冲突、错片、漏项均应停止，重新核对模型来源。

以下步骤适用于只有一层目录的模型。两台机器分别在 Adapter 仓库根目录中
执行。将 `MODEL` 设为本机原始目录的绝对路径，保留已有索引及所有权重。
在空目录内建立链接，启动服务时使用输出的 `VIEW` 路径。

```bash
python -S -m tools.vllm_pd_checkpoint scan "$MODEL"
```

确认上述失败由旧比例因子名导致后再执行。不将输出重定向到原模型目录。

```bash
set -eu
VIEW=$(mktemp -d)
INDEX=model.safetensors.index.json
python -S -m tools.vllm_pd_checkpoint scale-index "$MODEL" > "$VIEW/$INDEX"
find "$MODEL" -mindepth 1 -maxdepth 1 ! -name "$INDEX" -exec ln -s -t "$VIEW" -- {} +
python -S -m tools.vllm_pd_checkpoint scan "$VIEW" --full --workers 8 > "$VIEW.full.json"
echo "$VIEW"
```

将两台机器的 `$VIEW.full.json` 分别保存为 `p.json` 与 `d.json`，执行
`python -S -m tools.vllm_pd_checkpoint compare p.json d.json`。只有命令全部成功
才允许用新路径验证。该索引工具不参与普通模型的加载流程。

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
