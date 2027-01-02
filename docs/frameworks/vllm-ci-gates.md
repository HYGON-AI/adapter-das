# vLLM L1.5 上游门禁与 L2 模型验收

入口全部归 Adapter，不修改 Core、Plugin 或上游测试。L1 宿主契约、L1.5 组件数值、L2 真实模型分别留证。

工作流从仓库变量 `HCU_VLLM_MODEL_ROOT` 读取模型根目录，未配置时使用
`/public/opendas/DL_DATA/llm-models`。例如目录为 `/model/qwen3/Qwen3-32B`
时填写 `/model`。L1.5、L2、并行、PP+MTP、数值和观测任务共用此设置。
Mooncake 仍通过独立参数指定具体模型。无需给 `vllm serve` 添加这个变量。
两卡 Mooncake CI 使用本地权重目录。启动前读取配置及分片头，
按预填充、解码的顺序检查设备，Store 复用同一顺序作为写入、回读端。
FP8 权重要求两端都为 gfx938。预检失败时两项均失败，原因见 `summary.json`
的 `placement_error`。W4A8、INT8 和 BF16 权重不受这条 FP8 权重限制。

### Mooncake 分层传输的 MTP 启动检查

适用于两个单机实例，P 使用 PCP + EP 高吞吐，D 使用 DP + EP 低延时。两端均用
上游 `MooncakeConnector`，在 `kv_connector_extra_config` 设置
`"transfer_mode":"layerwise"` 和对应的 `device_name`。用 `--cudagraph-metrics`
保留独立启动日志，各自就绪后在对应节点运行一条检查。MODEL 必须与本端的模型参数一致。
以下示例两端各用 8 张卡，MTP 每步起草 3 个 token。

```bash
python -m tools.vllm_parallel_profile --server-log server.log --model "$MODEL" \
  --side prefill --rdma-device "$P_HCA" --size 8 --width 3
```

```bash
python -m tools.vllm_parallel_profile --server-log server.log --model "$MODEL" \
  --side decode --rdma-device "$D_HCA" --size 8 --width 3
```

P 的 8 个 worker 属于 1 个引擎，D 的 8 个 worker 属于 8 个引擎。任一端配置、实际
DeepEP 管理器或 Mooncake 初始化 rank 不符都会失败。此处只验证启动。继续使用
`tools.vllm_mooncake_probe` 对照代理和直连请求，并核对两端 RDMA 计数、传输结果和图分派。
这一检查不适用于 DSpark 的分层连接器或独立单机 HumanEval。

### 同一服务的日志和指标

联合验收从同一端口读取 Prometheus 原始字节，再用一次只读的
`GET /v1/models` 把阶段、轮号和摘要写入该服务的访问日志。保持访问日志开启。
保留原模型提示与采样参数。默认采集本机回环端口，也可指定本机单播地址。
Python 前端的联合验收每端只接受一个 API 进程。DP 大于 1 且默认会启动多个
API 进程时加 `--api-server-count 1`，保留原有 DP 数。该选项仅用于明确验收日志的来源。
如服务端口为 8000，可省略 `--port`。每轮使用新目录。日志与指标应保留在受信环境内。

在预热完成、服务空闲且统计刷新后执行。设置 `SERVER_LOG` 为该服务从启动开始的完整日志。

```bash
WINDOW=$(mktemp -d)
python -m tools.vllm_metric_window before --server-log "$SERVER_LOG" --out "$WINDOW"
```

仅在这个窗口中发起计分请求。等待请求结束、指标和图表刷新后执行。

```bash
python -m tools.vllm_metric_window after --server-log "$SERVER_LOG" --out "$WINDOW"
```

生成的 `eval.before`、`eval.after` 对应 `evalgraph.before`、`evalgraph.after`。
双节点时在首端记录第一条命令打印的轮号，在另一端的 before 命令增加
`--round "$ROUND"`，两端各用自己的目录、端口和服务日志。两端都完成 before
再开始评测。下文用 `p.before` 和 `pgraph.before` 表示 P 端两类文件，
D 端和 after 同理。只有原始抓取、没有访问标记的旧记录须重新采集。

服务只监听 IB 地址时，在该节点本机执行采集。两次都指定服务实际监听的
IP 和端口。仅接受本机单播 IP，不跟随重定向。监听回环地址时省略
`--host` 即可。保留工具写入的 `eval.endpoint`，切换地址或端口须重新开始一轮。

```bash
python -m tools.vllm_metric_window before --host "$P_IP" --port "$P_PORT" \
  --server-log "$P_LOG" --out "$P_WINDOW" --round "$ROUND"
# 等两端完成 before，执行评测，待图和指标刷新。
python -m tools.vllm_metric_window after --host "$P_IP" --port "$P_PORT" \
  --server-log "$P_LOG" --out "$P_WINDOW"
```

普通 Mooncake 的 P 和 D 端都须在窗口内记录相同数量的成功聊天请求。
前后端可分别选择 Python 或 Rust。P 端无需提供图调度表。若另有本机
bootstrap 进程，其 PID 必须与 Mooncake 的零号 worker 一致。
这些检查用于防止混用历史数据，不能对抗能改写全部日志与原始记录的操作者。

### 分层 MTP 的双节点评测

在不接收其他请求的服务上，先给每个 D 引擎做预热，确认草稿位置指标齐全。
以下命令从两个节点各自的 Adapter 根目录执行。P 端监听本机 IB 地址，D 端用回环地址。
将 `P_HCA` 和 `D_HCA` 设为两端 Mooncake 使用的设备名。HCA 端口默认用 1，
其他端口在对应的 before 命令加 `--rdma-port` 和端口号。

两端空闲后先在 P 端采集。记下输出的轮号。

```bash
P_WINDOW=$(mktemp -d)
python -m tools.vllm_metric_window before --host "$P_IP" --port "$P_PORT" \
  --server-log "$P_LOG" --out "$P_WINDOW" --rdma-side prefill --rdma-device "$P_HCA"
```

在 D 端输入同一轮号，再采集 D 端起点。

```bash
read -r ROUND
D_WINDOW=$(mktemp -d)
python -m tools.vllm_metric_window before --port "$D_PORT" --round "$ROUND" \
  --server-log "$D_LOG" --out "$D_WINDOW" --rdma-side decode --rdma-device "$D_HCA"
```

两端起点都采集成功后，经代理运行 EvalScope HumanEval 前 32 题。等两端空闲、
指标和图表刷新后，回到 P 端原终端采集终点并检查角色调度。

```bash
python -m tools.vllm_metric_window after --host "$P_IP" --port "$P_PORT" \
  --server-log "$P_LOG" --out "$P_WINDOW"
python -m tools.vllm_parallel_profile --side prefill --model "$MODEL" \
  --size 8 --width 3 --rdma-device "$P_HCA" \
  --before-log "$P_WINDOW/evalgraph.before" --server-log "$P_WINDOW/evalgraph.after"
```

回到 D 端原终端执行以下两条命令。

```bash
python -m tools.vllm_metric_window after --port "$D_PORT" \
  --server-log "$D_LOG" --out "$D_WINDOW"
python -m tools.vllm_parallel_profile --side decode --model "$MODEL" \
  --size 8 --width 3 --rdma-device "$D_HCA" \
  --before-log "$D_WINDOW/evalgraph.before" --server-log "$D_WINDOW/evalgraph.after"
```

采集器在 P 端读 `port_xmit_data`，在 D 端读 `port_rcv_data`。结束时沿用起点的
角色、设备和端口。原始计数随指标一起写入快照，由服务访问日志里的摘要校验。
双节点检查使用本轮轮号和 Linux 启动标识的组合摘要，快照不保存原始启动标识。
同一端重启、两端来自同一次系统启动、用旧轮次的独立计数文件代替快照都会失败。
端口增量可能包含其他流量，仍须同时核对 Mooncake 传输量和外部 KV 命中。

`role_dispatch` 只回答该端的工作是否命中预期图。P 要看到实际 PIECEWISE，
D 要看到按 `1 + 草稿宽度` 分组的 FULL，两个窗口都不能混入 NONE。每端独立检查
32 条聊天请求、服务进程、并行轴、DeepEP 管理器、连接器、设备与 RDMA worker。
P 端可能另有引导服务，只有已核实的第 0 号 worker 可以提供它。
`graphs.verdict` 保留完整的图覆盖要求。远端 KV 全命中时，MTP3 可能只剩
4 token 的 FULL 调度。即使 D 端角色检查通过，缺少 PIECEWISE 仍返回非零。
若唯一缺项是 PIECEWISE，图报告会给出 `missing_dispatches_only=["PIECEWISE"]`。
首张排除表有无该模式都不改变角色判断，首表不计数。不能按诊断文案判定角色。
发生 worker 降级、捕获证据缺失或统计异常时，不得使用此例外。
直连预热不得拼入计分窗口。单端报告不证明端到端精度或传输成功。

当 CI 已能在同一受信目录读取两端记录时，可用一次命令联合复核。
`P_WINDOW`、`D_WINDOW` 在验收机上分别指向本轮两端的快照目录。
`RUN` 指向 EvalScope 结果目录。不要把服务日志或请求内容贴到 MR。
使用 `--expected-generation` 校验本次实验的采样配置，示例对应 16K 上下文。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" \
  --require-thinking --require-reasoning-content --minimum-passed 32 \
  --expected-generation '{"max_tokens":15360,"temperature":1,"top_p":0.95,"seed":0,"timeout":3600,"retries":0,"enable_thinking":true,"batch_size":8}' \
  --layerwise-mtp "$P_WINDOW/evalgraph.before" "$P_WINDOW/evalgraph.after" \
  --graph-logs "$D_WINDOW/evalgraph.before" "$D_WINDOW/evalgraph.after" \
  --rdma-devices "$P_HCA" "$D_HCA" --parallel-size 8 --draft-width 3 \
  --mooncake-metrics "$P_WINDOW/eval.before" "$P_WINDOW/eval.after" \
                     "$D_WINDOW/eval.before" "$D_WINDOW/eval.after"
```

验证稀疏 MLA 的打包 KV 时，两端服务使用
`--attention-backend FLASHMLA_SPARSE --kv-cache-dtype fp8_ds_mla`。
在分端检查命令和上面的联合验收命令中追加 `--require-packed-mla`。
检查每端启动时的实际层表。主干和 MTP 自注意力必须由同一个已注册的
Mooncake Worker 输出，进程号和并行组须匹配，两个角色都要标出指定后端与 KV 格式。
索引器有独立的缓存格式，不计入这两行。计分期间若重新输出层表，需重新采集窗口。
此检查不改变图覆盖和 RDMA 的通过条件。

同机 PD 或缺少绑定计数的历史快照可以单独复核普通 Mooncake 指标和图调度。
将上述命令从 `--layerwise-mtp` 到 `--rdma-devices` 的三行换成下列参数。
该结果不计作双节点分层 MTP 验收。
缺少引擎、无外部 KV、草稿位置缺失或任意位置全程未被接受都会失败。

```text
--graph-logs "$D_WINDOW/evalgraph.before" "$D_WINDOW/evalgraph.after" --expected-graph-mode FULL_AND_PIECEWISE \
--prefill-logs "$P_WINDOW/evalgraph.before" "$P_WINDOW/evalgraph.after" \
--verify-chat-window --expected-frontend python --expected-decode-engines 8 \
--require-active-decode-engines --draft-width 3 --require-all-draft-positions \
```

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
用前文的采集命令保存两端的测量窗口。此处 D 端日志分别记作 `graph.before` 和 `graph.after`。
日志要含启动时的 worker 与缓存组记录。下例要求在评分期间实际使用两种图。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$SERVED_MODEL" \
  --minimum-passed 32 --require-thinking --require-reasoning-content \
  --mooncake-metrics "$RUN/p.before" "$RUN/p.after" "$RUN/d.before" "$RUN/d.after" \
  --prefill-logs "$RUN/pgraph.before" "$RUN/pgraph.after" \
  --transfers-per-task 8 --draft-width 5 --expected-decode-engines 8 \
  --require-active-decode-engines \
  --graph-logs "$RUN/graph.before" "$RUN/graph.after" \
  --expected-graph-mode FULL_AND_PIECEWISE --verify-chat-window --verify-dspark-receipts \
  --rdma-rx-counters "$RUN/rdma.before" "$RUN/rdma.after" \
  --rdma-tx-counters "$RUN/tx.before" "$RUN/tx.after"
```

P 端的传输计数按提交批次统计。同一批可包含多个请求。严格验收分别检查提交次数、
逐请求回执和图覆盖。任一项不足，即使 32 题全部答对也不能通过。

`--verify-dspark-receipts` 从两端启动日志的 `GPU KV cache size` 记录识别调度进程，
再按传输 ID 关联两端调度窗口和 D 端工作进程的回执。两端的上下文边界须相同。
P 和 D 可以使用不同的组号，D 命中前缀缓存后只接收尾部。每组接收页数须符合
本地调度记录，且在 P 端相同块大小的可用范围内。该检查不证明每个发送 rank
均参与了传输，逐 rank 归属需要额外的分层日志。

可用下列命令单独诊断两端回执。汇总结果中的 `paired_transfers` 给出配对数，
不输出原始 ID。只有 D 端日志时，可省略 `prefill_logs` 参数做本地诊断，
此时结果没有 `paired_transfers`，不能据此判定两端配对成功。

```bash
python - "$RUN/pgraph.before" "$RUN/pgraph.after" "$RUN/graph.before" "$RUN/graph.after" <<'PY'
import json
import sys
from pathlib import Path
from tools.vllm_mooncake_probe import dspark_receipt_window

p0, p1, d0, d1 = (Path(p).read_text(encoding="utf-8") for p in sys.argv[1:])
print(json.dumps(dspark_receipt_window(
    d0, d1, expected_requests=32, expected_decode_engines=8, prefill_logs=(p0, p1)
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

### MTP 短测的验证次数和接受次数

G2–G4 前后从同一个空闲引擎采集指标。查看两种模式的 `result.json` 中
`speculation.verified_by_position` 和 `speculation.accepted_by_position`。
例如 12 次固定宽度为 3 的草稿，验证次数为 `[12,12,12]`，接受次数为
`[10,5,0]`，表示第三位参与了验证，但该窗口没有样本接受第三位。
接受数必须逐位不增且合计与接受总数一致。验证次数缺失、计数重置、宽度
错误或首位完全没有接受时检查失败。旧版报告若缺少验证次数，请重新运行。
EvalScope 和并行长窗口仍要求每个位置实际接受过 token。

### 聊天请求与模型采样

先检查权重目录中的模型卡和 `generation_config.json`。本次 Qwen3.5-35B-A3B 权重配置中
已有温度 1、top_p 0.95 和 top_k 20，缺少通用思考示例中的 presence_penalty。
`vllm_q35_mtp_v036.json` 使用 `model_sampling: true`，另在通用聊天请求中通过
`chat_presence_penalty: 1.5` 补这一项。清单未指定时不发送该字段。参数范围为 −2 到 2。
不要修改模型文件、服务默认值或 HumanEval 的生成参数。原始配置和补充参数后的记录分开报告。
两次启动的 `chat_options` 不同，配对验收失败。

### 可扩展 KV cache 与推测采样显存

使用同一份权重分别测 eager 和默认图。运行前确认两张卡空闲，并把模型根目录改成
本机的实际目录。保留默认并发参数，以便覆盖预热中完整的草稿验证批次。

```bash
python -B -m tools.vllm_model_suite q35-int8-tp2-ep-mtp3-fa \
  --manifest tests/manifests/vllm_q35_mtp_v036.json --devices 0,1 \
  --out "$PWD/q35-sampling-$(date +%s)" --model-root /model --compare-graphs
```

检查两份服务日志的 `Memory after warmup` 和 `GPU KV cache size`。确认主干与草稿
都使用 FLASH_ATTN，核对各个草稿位置的接受数、工具、长请求以及配对 G5。
预热显存留量由词表大小、调度上限和 Core 的验证分块共同决定。仅调整可扩展 KV
使用的峰值下限，不修改采样参数。关闭自定义算子后，Core 的 PyTorch 排序仍需
同样的预留。留量增加时可用 KV 容量可能下降。对照时可用
`HCU_DISABLE_OPS=vllm_sampling` 关闭这项调整，常规启动不需要额外开关。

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

#### 自动工具调用的模板检查

对于正在验证的新模板，在独立于精度测评的窗口执行以下命令。按实际服务替换模型路径和端口。

```bash
python -B -m tools.vllm_tool_probe 8000 /model/Qwen2.5-VL-72B-Instruct-quantized.w8a8 \
  --without-thinking --check-tool-render --compute-order
```

探针请求生成时返回输入 token，核对数量，再与 Core 默认提供的 `/tokenize`
逐项比较。仅在一致时分别改变工具名和参数名，检查输入是否变化。
此选项仅用于自动工具选择，默认关闭，不需要开启额外路由。
`changed` 表示原始输入和两个对照的 token 序列两两不同，且再次分词原请求得到相同序列。
此检查不重复生成，仍需真实调用的结构和参数正确。
`indistinguishable` 表示两个对照产生同一序列，`unstable` 表示原请求再次分词时发生变化。
两种情况均无法将变化归因于对应字段，检查不通过。
`name_unchanged` 或 `parameter_unchanged` 表示对应变化未影响输入，应复核聊天模板。
`prompt_mismatch` 表示分词结果与真实生成输入不一致，`unavailable` 表示接口不可用或返回无效。
两者都不能证明模板忽略了工具。记录中不保存 token、模板内容或模型的回答。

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

单独复查 Triton KV 时，在 Adapter 根目录用一张已分配的空卡执行以下命令。
这里的环境变量仅供 L1 隔离测试使用。

```bash
HCU_ADAPTER_HOST=vllm VLLM_PLUGINS=none python -m pytest -p tools.vllm_lane \
  tests/adapter/cases/vllm_triton_kv_device.py -q --no-header
```

核对 `VLLM-RESULT passed=5 incomplete=0`。第一项检查 E5M2 原始字节与无效槽。
其余两组各测 BF16 和该架构对应的 FP8 缓存。

- 跨页解码时更换前缀页、写入槽及 Q/K/V 后回放。
- 长文预填充使用 6 个查询头共享 1 个 KV 头，倒序物理页，分别重算最后
  1,314 和 34 个 token。逻辑序列相同，长度为 120,098。查询分块边界两侧、
  首尾页有不同的标记值。每个输出位置与独立的因果注意力参考值比较。

这两组只验证算子。服务端的实际后端、图调度、路由和最终答案需要独立验证。

复测时使用构建 wheel 的同一提交。若在隔离目录中执行，请保留完整的
`tests/` 及其夹具，包括 `tests/tools/` 的稀疏索引探针。环境变量契约还会读取
`docs/env-vars.md`。只打包测试入口文件会导致运行中途找不到依赖。
当前 PR 工作流设置 `HCU_L1_TIMEOUT_SCALE=2`，即每个文件最多 600 秒。
单个用例及其子进程仍受各自的等待限制。每轮分片都使用新目录，保留首轮失败。
汇总后按卡型核对未执行项。例如 gfx936 上的 AITER 套件会跳过 gfx938 专用的
EP2 图回放，应在 gfx938 上另行验证，两个报告分别存档。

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

### 图对照的配对检查

用同一条 `--compare-graphs` 命令启动两端。检查两份 `result.json` 的
`graph_services` 与各自实际服务名，以及汇总的 `same_graph_pair`。
两端允许端口不同，eager 必须有 `--enforce-eager`，图端必须启用图计数。
Rust 图端额外加载 worker 探针。编译后端和预填充捕获尺寸只配置图端，
显式算子配置要一致。模型路径、长度、注意力后端、KV 等其余参数必须匹配。
Rust 探针读取拓扑时允许编译配置中的 Core 动态形状枚举。枚举不能充当并行维度。
若两端都返回了 Top-5，先比较首个分歧位置的候选分数。同分但选词不同仍判失败。
新版不接受两份相同的图报告、跨轮拼接或缺少配对记录的旧报告。
需要重新跑完整对照，不能为已有结果事后补写别名。

### HCU 0.36 服务关停

默认请求策略下，HCU 的 `vllm serve` 给 worker 和 EngineCore 最多 90 秒完成清理。
清理完成后立即返回。沿用官方 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS`，
用户显式值优先。关闭 `VLLM_HCU_USE_CUSTOM_OPS` 或指定正数 `--shutdown-timeout`
时，Adapter 不设置这个默认值。后者控制在途请求的排空时间。
关闭可选算子后，Core 仍可能冻结 Triton 引用。退出回调只在解释器结束且已加载
Triton、冻结堆非空时解冻，不改变推理期 GC 策略、请求排空时间或算子选型。

CI 的 worker 默认等待 90 秒，控制器给服务主进程的等待上限为 150 秒。
就绪超时或请求校验出错时，仍先通知服务主进程回收子进程。原始错误保存在
`error`，退出码、耗时和清理失败详情保存在 `shutdown`。检查服务日志中的
设备故障、泄漏和内部强杀，日志缺失不能通过。即使清理成功，本轮仍判失败。
操作员取消任务时保留本次进程组的快速回收路径。

验证服务本身的默认值时，直接运行 Python 和 Rust
前端，先确认没有预设 worker 超时。完成请求后给服务主进程发送 SIGTERM，
分别核对引擎、worker、前端、进程组和显存。主进程返回 0 仍需检查内部强杀日志。
复核旧行为时可单独指定 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=15`。

### 默认模型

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

## EvalScope 1.16.0 的 32 题和 64 题验收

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

对于单节点 Python MTP 服务，在启动时加入 `--cudagraph-metrics`。预热后等服务空闲，
在同一个 32 题窗口前后各保存一次完整服务日志和 `/metrics`。例如评测 PCP8 + EP8 +
MTP3 时，在 Adapter 仓库中运行下面的命令。将 `RUN` 和 `MODEL` 分别设为本轮 EvalScope
输出目录和实际模型路径。以下示例预先要求 32 题全部通过，并检查思考计量及内容是否存在。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" \
  --mtp-layout pcp --parallel-size 8 --draft-width 3 \
  --graph-logs "$WINDOW/evalgraph.before" "$WINDOW/evalgraph.after" \
  --speculative-metrics "$WINDOW/eval.before" "$WINDOW/eval.after" \
  --require-thinking --require-reasoning-content --minimum-passed 32
```

同一入口支持 `--mtp-layout tp`、`pcp`、`dp` 和 `ifb`。四项分别检查纯 TP、
PCP+EP 的 DeepEP 高吞吐、DP+EP 的 DeepEP 低延时和单机 DP+EP 的
allgather_reducescatter。后两项都要检查每个解码引擎。指标中每个草稿位置均须
有接受记录。窗口内必须恰好有 32 个成功的聊天请求。默认要求 FULL 和 PIECEWISE，
只有同一服务在窗口开始前明确记录 Core 的 PCP 限制，才按 PIECEWISE 验收。
此时无需再传 `--expected-graph-mode`。该检查不用于分离的 P/D 服务。

验证 Python 的 FULL_AND_PIECEWISE 时，把正式请求分散到多个统计周期。
例如 HumanEval 32 题可以先用上面的 `--eval-batch-size 8`，让首批请求完成后还有
短预填充。这个参数控制评测客户端并发，不改变服务的 `--max-num-seqs`。
一次并发提交全部题目时，预填充可能集中在首张统计表。此时即使等到解码结束，
后续表也可能只有 FULL。按下列证据分别处理。

- `PIECEWISE dispatch only in excluded boundary table` 表示首表有分段调度，
  但它可能包含窗口前的调度。保留失败结果，单独检查并发和请求到达时间。
- `no PIECEWISE dispatch observed` 表示窗口内没有观测到分段调度。
  检查实际批次大小、捕获范围和 worker 的降级记录。若同时有
  `Core changed FULL_AND_PIECEWISE to FULL_DECODE_ONLY`，须排查编译子模块
  和可中断图支持。不能通过修改验收模式让降级结果通过。

独立 EvalScope 评测支持 `--expected-graph-mode FULL_DECODE_ONLY`。
仅当服务实际选择了这个模式时使用，例如 [Ling-3.3-flash 官方配方](https://recipes.vllm.ai/inclusionAI/Ling-3.3-flash)。
Python Core 会延迟汇总调度。首张新增表只做边界检查，计数单列在
`excluded_boundary_dispatches`。等待下一张表出现后再取结束快照，后续表必须包含 FULL。
Rust Worker 逐次记录无需排除首条。允许出现 NONE，只有 NONE、混入 PIECEWISE
或只在窗口前观察到 FULL 均无法通过。该检查仅证明图调度，权重精度和稀疏选点另验。

单机 Python 可以联合检查 TP、EP 和 MTP，也可叠加 PP 或 DCP。复用上面的日志、
指标和评测参数，按服务的实际分组替换 `--mtp-layout` 所在行。

| 实际分组 | EvalScope 验收参数 |
|---|---|
| TP8，启用 EP8 | `--mtp-layout tp-ep --parallel-size 8 --draft-width 3` |
| PP2 × TP2，每个流水线阶段各有一个 EP2 组 | `--mtp-layout pp --parallel-size 2 --tensor-parallel-size 2 --draft-width 3` |
| TP4 内两个 DCP2 组，EP4 | `--mtp-layout dcp --parallel-size 2 --tensor-parallel-size 4 --draft-width 3` |

这三种布局都只启动一个 DP 引擎。启用 `--enable-expert-parallel` 且只有 TP 轴时，
用 `tp-ep` 并只传一次并行度。纯 TP 继续用 `tp`。这些参数只交给验收工具。
用 `--model` 传首个服务别名，未设别名时传权重路径。
验收分别核对 CLI 与引擎里的权重路径、服务名、图模式和实际 worker 分组。
保留原始进程前缀与 rank 日志。窗口内重启、缺少 rank、混入其他进程或使用
其他服务的指标均失败。布局验收不代表所选模型或注意力实现支持对应的并行方式。

单机 IFB 基准可省略 `--all2all-backend`，也可显式选择 `auto` 或
`allgather_reducescatter`。用 `python -m tools.vllm_parallel_probe --layout ifb`
做短请求检查时，和 EvalScope 一样，启动日志必须已有 `AgRsAll2AllManager`。
记录缺失、出现其他通信管理器或配置 KV 传输时均不通过。MoE 计算后端单独选择，
不能从通信后端推断是否用了 AITER 或 DeepGEMM。

### 单轮采集与回放

每轮使用新目录。先在独占的 TP2、MTP3 服务上采样，再用同一日志回放。
此例要求已开启 `--cudagraph-metrics`，`MODEL` 与启动时的模型路径一致，
`SERVER_LOG` 指向服务日志，`OUT` 指向本轮尚未创建的目录。

```bash
python -m tools.vllm_parallel_probe --model "$MODEL" --layout tp --size 2 --width 3 \
  --server-log "$SERVER_LOG" --out "$OUT"
python -m tools.vllm_parallel_probe --model "$MODEL" --layout tp --size 2 --width 3 \
  --server-log "$SERVER_LOG" --out "$OUT" --replay
```

探针将两次指标快照的 SHA-256 与日志边界、请求记录一同保存在 `answers.json`。
它会自动完成前述访问标记，无须另行截取快照。非默认端口采集时请加 `--port`。
原始运行与回放均核对启动端口、同一轮号、预热及正式请求编号、API 进程与图表来源。
替换快照或缺少摘要会阻止回放，旧记录须重新采集。单个请求超时仍保存其他结果，
失败项保留编号和异常类型。图统计按完整行验收，错误行不能被有效行抵消。

EvalScope 按引擎核对服务身份、空闲状态、请求总量和解码输出 token，
若有时间戳和直方图也核对服务起始时间、各桶及其增量。Mooncake 分别核对两端，
不将预填充端的输出 token 与解码端相加。仅有聚合数的历史指标不能通过验收。
单独采集的同名服务可能产生完全相同的计数和分布，无法据此判定来自同一轮。
双前端矩阵用官方 `--served-model-name` 和 EvalScope 的 `--model` 绑定轮次。
例如清单前缀 `hy41-w8`、窗口 `w8-rust=hy1323` 的两个参数都用
`hy41-w8-rust-hy1323`。新一轮重选目录名。普通服务不需要此别名约定。

回到推理容器，从 Adapter 仓库运行。这里以 32 为严格门槛。正式 CI 要在运行前确定
对应场景的门槛。报告检查遇到截断、缺题、计分不一致或思考证据不足时返回非零。

```bash
/tmp/he036/env/bin/python -m tools.vllm_evalscope /tmp/he036/qwen3 --model /models/Qwen3-8B --require-thinking --minimum-passed 32 --expected-generation '{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":1.5,"seed":0,"timeout":1800,"retries":0}' > /tmp/he036/qwen3-summary.json
```

隔离判题入口和公共验收默认检查 HumanEval 前 32 题。若计划检查前 64 题，先准备编号
0–63 的完整题集。将上述 `--dataset-args` 指向该目录，使用 `--limit 64` 和新输出目录。
隔离判题入口只接受一个 `--limit`，可选 32 或 64。省略时向 EvalScope 显式传入 32。
题目按返回的 ID 去重，允许乱序返回。遇到重复或越界题会在执行该题前终止，缺题也会失败。
单轮验收与双前端矩阵都接受
`--task-count 64`。矩阵的每个模型与前端组合必须单独完成 64 题并全部答对。
检查器不从已有报告推断题数。遗漏、重复、答题与判题编号不一致或 32 题数据混入
64 题窗口都应失败。启用 PD 检查时，两端的请求数要分别等于题数。
`tools.vllm_parallel_profile` 的 `--before-log` 模式与 `ci.vllm_pd_report` 也接受
`--task-count 64`。调用 Mooncake PD 证据工作流时设置 `task_count` 为字符串 `'64'`。
上述入口都默认检查 32 题。题数独立于每题的提交次数与解码引擎数量。

下例按满分要求复核一次开启思考的长输出对照。先把 `RUN` 和 `MODEL` 设为本轮
EvalScope 的输出目录和模型名。只在这轮请求的 `extra_body` 里设置
`thinking_token_budget`，与 `chat_template_kwargs` 同级。思考和正文共用总输出上限。
报告的 `passed` 保留 EvalScope 原始判题数。`complete_passed` 只计正常结束、
正文非空且代码判对的回答。`incomplete_passes` 列出判对但截断或缺少正文的题号，
同一题只列一次。即使从截断内容中提取出正确代码，验收仍会失败。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" \
  --task-count 64 --minimum-passed 64 --require-thinking --require-reasoning-content \
  --expected-generation '{"temperature":0,"max_tokens":32768,"batch_size":8,"retries":0,"timeout":4200,"enable_thinking":true,"thinking_token_budget":4096}'
```

当 Step-5 等模型的聊天模板已包含思考起始标记时，上游解析器可能返回思考段却把思考 token 记成零。使用相同报告分别核对内容与计量。前者要求每题含非空、未遮蔽的结构化思考段，只保存字符数。后者仍要求服务端记录正数，不能用字符数替代。两个参数一起指定时必须同时满足两项要求。

```bash
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-reasoning-content
python -m tools.vllm_evalscope "$RUN" --model "$MODEL" --require-thinking
```


`python -m tools.vllm_mooncake_probe` 默认给参考端和代理端各 32 个生成 token。
MiniMax M2 等始终开启思考的模型可在探针命令中追加 `--max-tokens 512`，两端共用这一正整数上限。
两端均须以 `stop` 结束，且 `message.content` 的正文或其中的 `text` 段拼接后须精确匹配回执号，只有思考内容时检查失败。

长输入对照可在同一探针命令追加 `--receipt-repeats 4096 --min-external-tokens 16384`。
第一项控制两次请求中填充句子的重复次数，实际输入长度由分词器决定。给思考和最终答案留出生成预算。
第二项要求代理请求期间 P 和 D 各完成一次请求，D 的生成量与响应 usage 一致，
外部 KV 只由本次完成请求的 D 引擎消费，且数量在指定下限与实际输入长度之间。
直连请求使用独立的缓存盐，在传输快照之后执行。长短探针均应放在正式评测窗口外。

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
vLLM 构建和设备。SGLang 读 `ci/ci_docker_image`。vLLM 的 PR 与 Nightly 使用
现有 Daily 发布的版本标签。每轮根据仓库变量 `HARBOR_SITE` 和 `ci/line_card.json` 中的
`targets.vllm.image_repository`、`version` 生成一次 `<仓库>:<版本>-latest`，供所有子任务使用。
标签会随同版本发布更新。优先使用镜像已安装的 Core，不重复下载或安装。
手动 G5 可用受信变量指定镜像。

在同一个容器验证 Core 版本和安装位置，再核对测试归属。

```bash
HCU_ADAPTER_HOST=none python3 -I ci/vllm_runtime_check.py
python3 -m pytest -q tests/adapter/test_ci_vllm_workflows.py tests/adapter/test_ci_vllm_lane.py tests/adapter/test_l1_gate_ownership.py
```

Core 的公开版本须匹配 `ci/line_card.json`，允许 DTK 本地构建后缀。只有 L1 临时容器
移除 Plugin 以验证 Adapter 单独发现。其余任务保留镜像的 Plugin。依赖 Core 的参考
测试通过 `tests/manifests/sglang_lane_vllm_host_exclusions.txt` 从 SGLang 两段移交
到 vLLM，混合文件按函数移交。原生 MLA 由原来的逐卡参数组执行，不能重复或丢失。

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
| `vllm-numerics` | 0 | 固定 Qwen2.5-0.5B-Instruct，BF16 开关一致性和独立 FP8 探针 |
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

### Qwen 的多卡 L2 和双前端图执行

在 `hcu-nightly-test.yml` 手动运行时，选择包含 vLLM 的任务，`vllm_l2_models` 填下表中
**一个** ID。四卡 runner 上先按清单检查所需卡的空闲状态，模型根目录由
`HCU_VLLM_MODEL_ROOT` 指定。现有默认单卡列表和定时任务保持原样。

| 模型 ID | 设备 | 主要检查 |
|---|---|---|
| `q38-27b-bf16`、`q38-27b-int8` | 0、1 | TP2、MTP3、前缀缓存 |
| `q36-27b-bf16-fa`、`q36-27b-int8-fa`、`q36-35b-a3b-bf16-fa` | 0、1 | TP2、MTP3，35B-A3B 开 EP。主干指定 `FLASH_ATTN`，逐 Worker 核对草稿继承，长度自动适配 |
| `q38-27b-bf16-fa`、`q38-27b-int8-fa` | 0、1 | TP2、MTP3、前缀缓存，`--max-model-len -1`。只在主干指定 `FLASH_ATTN`，核验同一 Worker 的主干和 MTP 层表 |
| `q38-27b-prefix` | 0、1 | 另测 64 token 边界和共享检查点 |
| `q4-ple-w4a8`、`q4-ple-w8a8` | 0、1 | TP2、EP、MTP3、工具调用和前缀缓存 |
| `q38-next-int8` | 0–3 | TP4、EP、MTP3、工具调用和前缀缓存 |
| `q4-ple-w4a8-tp-aiter`、`q4-ple-w8a8-tp-aiter`、`q4-ple-fp8-tp-aiter` | 0、1 | 纯 TP2、MTP3、AITER 主干 40 层及草稿 1 层 |
| `q38-next-int8-tp-aiter`、`q38-next-fp8-tp-aiter` | 0–3 | 纯 TP4、MTP3、AITER 主干 48 层及草稿 1 层 |

清单中 `manual_l2: true` 的条目可从手动工作流选择。FP8 权重只在 gfx938 执行。
纯 TP 专项要求安装与 vLLM 版本匹配的 Plugin。两次服务均须确认引擎选用
`--moe-backend aiter`，同一 Worker 的两张层表须与清单一致。W4A8 主干允许
配 INT8 草稿。层表仅证明后端选择，内部 ASM、MOE_C 或 Triton 需另查实际调用。

单填 ID 时对照 Python 的 eager 和默认图。加 `:rust` 时在 Rust 前端做同一对照。
例如 `q4-ple-w8a8:rust`。加 `:frontends` 时对比 Python 与 Rust 的服务功能，
该项不采集图执行统计。不要把仅有捕获日志的结果记作 G5 通过。

在已安装配套 wheel 的独占环境下，也可从 Adapter 根目录逐项执行。以下两条命令分别
验证同一清单的两种前端。将模型根目录改成实际挂载点，复测时使用新的结果目录。

```bash
python -m tools.vllm_model_suite q4-ple-w4a8 \
  --manifest tests/manifests/vllm_qwen_mtp_v036.json \
  --model-root /model --devices 0,1 --compare-graphs --graph-frontend python \
  --probe-logprobs --out results/q4-w4a8-python

python -m tools.vllm_model_suite q4-ple-w4a8 \
  --manifest tests/manifests/vllm_qwen_mtp_v036.json \
  --model-root /model --devices 0,1 --compare-graphs --graph-frontend rust \
  --probe-logprobs --out results/q4-w4a8-rust

python -B -m tools.vllm_model_suite q4-ple-w4a8-tp-aiter \
  --manifest tests/manifests/vllm_qwen_mtp_v036.json --model-root /model \
  --devices 0,1 --weight-loading multithread --compare-graphs --probe-logprobs \
  --graph-frontend python --startup-timeout 3600 --out results/q4-w4a8-tp-aiter
```

`--graph-frontend` 仅用于 `--compare-graphs`。清单已指定前端时，两者必须一致。
在 `default/result.json` 分别检查 `graphs` 与 `probe_graph_window`。前者记录服务
自启动到原始请求结束时的统计，后者仅包含两条短请求对应的日志区间。
两份记录都要求 FULL 和 PIECEWISE 实际执行，且统计来源必须与前端一致。
在单 DP 的 Rust 任务中，TP2 和 TP4 的输出 rank 均为 0，TP2 + PP2 的输出 rank 为 2。
普通单卡夜测也逐个核对清单要求的采样、双图与 logprobs 测试和两次启动的实际卡号。
关闭 logprobs 回放时仍执行窗口检查。保留同目录的 `server.log`，方便通过
`recheck_probe_window` 复算字节区间和摘要。

### 共享前缀检查点的相邻边界

在独占的本地引擎上按顺序执行。以下示例使用 TP2、MTP3 和默认图策略。
测试另开终端，在 Adapter 源码根目录执行。两处模型路径和匹配粒度必须相同。

```bash
vllm serve /llm-models/qwen3.8/Qwen3.8-27B \
  -tp 2 \
  --max-model-len 16384 \
  --max-num-seqs 64 \
  --prefix-match-unit 64 \
  --enable-mamba-shared-prefix-checkpoint \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --model-loader-extra-config '{"enable_multithread_load":true}'
```

```bash
MODEL=/llm-models/qwen3.8/Qwen3.8-27B
python -m tools.vllm_prefix_probe --model "$MODEL"
python -m tools.vllm_prefix_probe --model "$MODEL" --extend-prompt
python -m tools.vllm_prefix_probe --model "$MODEL" --sweep-match-unit 64
python -m tools.vllm_prefix_probe --model "$MODEL" --sweep-suffix-unit 64
```

`verify_prefix_cache` 用例开启共享检查点并指定匹配粒度时，模型套件独立记录
`prefix-cache`、`prefix-extension`、`prefix-boundaries` 和 `prefix-suffixes`，逐项比较 eager 与默认图。
边界探针将同一段长文本分词一次。两轮各自使用新的盐值，按顺序发送较短提示、
同盐完整输入、换盐完整输入和原盐完整输入。两次冷请求须零命中，热请求须精确命中
预期边界，重放须对齐且不能退回更短的前缀。所有完整输入的八个输出 ID 须一致。
报告保留计数和首次差异位置，省略文本、盐值和 ID。

后缀探针固定两次命中的位置，每档做 4 次独立计量，粒度 64 时共 256 次请求。
以分词后长 4,155 的提示为例，预热输入长 2,080，四次命中应为 0、2,048、0、4,096。
完整输入从 4,097 增至 4,160，重放时实际剩余 1 到 64 个 token。额外文本单独分词，
不加 BOS。每档都核对回显、命中和输出，配对运行还会逐档比较独立冷请求的摘要。
原长度对应的一档必须与文本追加取得同一个冷参考。检查失败时保留其他长度的结果。
这两项专项探针参数传给 `tools.vllm_prefix_probe`，服务命令仍用上游匹配粒度参数。

CI 还会核对服务回显的输入 ID 与长度。若追加请求复用了预热请求生成的部分，
这些 token 也必须实际相同。每组独立冷请求的输入与八个输出 ID 仅保留一个
`cold_reference_sha256` 摘要。文本追加和相邻边界的完整输入共用同一参照。
配对运行要求 eager 和默认图、或 Python 和 Rust 的对应摘要一致。两端各自通过
重放仍可能产生不同答案。缺少摘要或摘要不符时，对应前缀项失败。旧报告需要重测。
盐值、端口和命中计数不参与摘要，各次请求的命中数单独检查。

例如 4155 个输入 token、匹配粒度 64 时，两个预热长度分别为 2080 和 2144，
预期命中 2048 和 2112。物理页长由模型与引擎决定。变更分块上限会改变预填充形状，
须另记一组结果。探针要求输入至少六个匹配单元，单元至少十个 token，以免预热生成
填满下一单元。此限制只适用于探针。任一检查失败时保留失败状态。

### 核验自动长度的实际边界

`tools.vllm_model_suite` 对 `max_model_len=-1` 的用例执行 `context-limit` 检查。
该项安排在精度、图调度及其他采样窗口之后。先记录 Core 的自动调整决策和
`/v1/models` 中的有效上限 L，再对同一个服务发送两条原始 token ID 请求。

1. 输入 L−1 个 token 并要求生成 1 个。核对 HTTP 200、完整回显的输入 ID、
   输出 ID 个数、停止原因和实际用量。拒绝截断或补入特殊 token。
2. 输入 L 个 token 并继续要求生成 1 个。核对 HTTP 400 和明确的长度拒绝原因。
   其他参数错误、连接异常或缺失记录都不能通过。

默认图和 eager 的剩余显存可能不同。两组分别以自己的最终上限为准，验收会
核对启动别名、命令、有效长度和计数。单卡 FP8 KV 和双卡 G5 均要求每组只有
一条引擎初始化记录，且其中的模型、别名、TP 和 `enforce_eager` 与该组一致。
显式要求的 `dtype` 和 `kv_cache_dtype` 必须各有一个匹配的顶层字段。
嵌套配置和字符串不参与匹配，顶层重复即失败。
单卡 FP8 KV 汇总时还会从工作流指定的模型根目录重新读取 Safetensors 分片头，
核对稠密 BF16 权重类型和数量。缺失分片或数量变化均视为验收失败。
单卡的两组注意力层表各自对照模型配置中的 `num_hidden_layers`。
每行须来自该组初始化日志中的 EngineCore，进程名与 PID 都要匹配。
同一进程的分段行可以合并，每行的模块数须与列出的层数相符，全部层号从 0
开始连续、无重复。只有首尾和数量的压缩摘要无法证明具体层号，不能通过。
探针以本机服务的分词器生成有效 ID 序列，独立测试容量。长文检索和答案质量
另用下文的 `tools.vllm_long_context` 和 HumanEval 验证。

已有独占服务时，可从 Adapter 根目录执行以下命令。示例服务的模型 ID 为
`/llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT4-w4a8`，有效长度为 131072。
指定过 `--served-model-name` 时使用该别名。此检查会占用一条接近满长度的请求，
请勿在共有流量上执行。

```bash
python -m tools.vllm_context_limit \
  --model /llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT4-w4a8 \
  --port 39921 --limit 131072
```

### 长输入检索与前缀复用

在独占的单引擎服务上单独计量。启用访问日志和 `--cudagraph-metrics`，
确保服务支持 `/tokenize` 并能在对话结果中返回输入 token ID。探针在计量前使用
服务端分词器校准，按 `/v1/models` 的实际 ID 请求，也可以使用已注册的模型别名。
默认请求开启思考，并要求每条回复都有思考内容。仅对事先确认的非思考组加
`--no-thinking`，不能用它掩盖思考解析失败。精确取码和思考内容分别记录。
在 Adapter 源码根目录运行。以下示例连接本机 8000 端口，服务日志为 `server.log`。

```bash
MODEL=/llm-models-qua/Hy4.1-flash/Hy4.1-flash-Channel-INT4-w4a8
python -m tools.vllm_long_context --model "$MODEL" --server-log server.log \
  --input-tokens 120000 --max-tokens 4096 --out "long-$(date +%s)"
```

若思考占满生成上限且未返回答案，先保留默认组的失败记录。另用新输出目录，
在同一条命令中追加 `--thinking-token-budget 1024` 做对照。此参数通过 Core
请求的 `thinking_token_budget` 发送，默认不传。预算须大于零、小于 `--max-tokens`，
不可与 `--no-thinking` 同用。服务须支持思考预算和逐请求用量统计。
对照组要求每条都有思考内容，且服务报告的 `reasoning_tokens` 为正并且不超过预算。
不保存思考原文。即使预算生效，缺失或错误的最终答案仍判失败。

请求失败时查看 `requests.jsonl` 的 `error_stage`。按执行顺序分别是请求前读指标
（`metrics_before`）、发送与接收（`chat`）、校验响应（`reply`）和请求后核对
前缀计数（`metrics_after`）。最后一步出错时保留已验证的回复统计，不推算命中数。
任一步失败都继续记录后续请求，整组验收仍失败。

MTP3 组追加 `--draft-width 3`。短答案可能没有覆盖全部草稿位置，检查本轮
`speculative.accepted_by_position`。任一位置为零时联合验收失败，即使取码全部正确。
Rust 组追加 `--frontend rust`，
服务端使用同一版本的 `--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker`。
先从 `/v1/models` 读有效长度，包括 `--max-model-len -1` 的自动配置结果。
报告以实际输入计数为准，允许模板在目标以上增加至多 1,024 个 token，
并检查完整生成预算仍在上下文内。每次换新输出目录，禁止其他流量进入窗口。

同一组编号记录依次查询中间、四分之三、四分之一位置，再原样重放最后一问，
最后换盐做独立冷对照。每次都要返回精确的六位数字、有思考和正常停止记录。
Core 默认稀疏保留检查点，第一次换题可能刚好越过上一条的重放边界。
保留这次命中数，要求第三个不同问题实际复用共享前缀，原题重放也要命中，
首尾冷对照均为零。逐次用服务回显的 ID 限制命中范围。独立检查生成量、
访问日志、前端归属和图调度。默认要求本轮同时命中 FULL 和 PIECEWISE。
按计划只捕获解码图时，给探针追加 `--expected-graph-mode FULL_DECODE_ONLY`，
并核实本轮有 FULL 调度。探针不从日志推断目标模式。Python 的第一张新增统计表
可能含有评测开始前的调度，因此排除该表。输出目录含本机原始服务日志
和指标快照，发布结果时只摘录计数，禁止上传原始日志。此项测检索正确性，
逐 token 一致性另走上面的前缀专项。

### DCP2 稠密 MLA 的长后缀与 MTP3

在独占的单机 Python 服务上验证 BF16 计算和 KV、稠密 MLA、TP 与 EP 同规模、
DCP2 和 MTP3。TP 可选 2、4、8，探针默认 8。DP、PP、PCP 均为 1，不接外部 KV。
保留默认前缀缓存、分块预填充、访问日志和图策略。以下以八卡 R1 W4A8 为例。
此处 V2 权重使用 V2_6 分词器。该分词器的默认模板不会传入工具定义，故显式使用
vLLM 0.36 的 R1 模板。下面两条命令都在 Adapter 根目录执行，假设配套源码在同级
`vllm` 目录。源码位置不同时只需修改 `--chat-template` 的文件路径。
使用新日志文件，探测期间不要发送其他推理请求。

```bash
vllm serve /model/DeepSeek-R1-0528-W4A8-V2 \
  --tokenizer /model/DeepSeek-R1-0528-W4A8-V2_6 \
  -tp 8 --decode-context-parallel-size 2 --enable-expert-parallel \
  --max-model-len 16384 --max-num-seqs 64 \
  --attention-backend FLASHMLA --moe-backend aiter \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser deepseek_r1 --enable-auto-tool-choice --tool-call-parser deepseek_v3 \
  --chat-template ../vllm/examples/tool_chat_template_deepseekr1.jinja \
  --model-loader-extra-config '{"enable_multithread_load":true}' \
  --host 127.0.0.1 --cudagraph-metrics > dcp-server.log 2>&1
```

验证原生 Triton 对照时，单独重启服务，只将 `FLASHMLA` 改为 `TRITON_MLA`，
两轮分别保存日志与结果。探针从同一 Worker 的主干和 MTP 层表核对实际后端，
同时检查显式指定的服务参数。未指定时以层表为准。MLA 预填充使用的
`FLASH_ATTN` 不能证明解码使用了 `FLASHMLA`。

服务就绪后，在同一目录另开终端执行。使用自定义端口时给探针加相同的
`--port`。设置服务别名时，`--model` 填第一个别名。

```bash
python -m tools.vllm_prefix_probe --model /model/DeepSeek-R1-0528-W4A8-V2 \
  --dcp-long-suffix dcp-server.log --tp 8 --expected-moe-backend aiter \
  > dcp-long-suffix.json
```

`--expected-moe-backend` 同时检查启动参数和引擎配置，不能证明每层算子都命中。
无需指定 MoE 后端时省略此项。探针从实际缓存块长计算 DCP2 匹配单元。每个后缀
依次测短提示、同盐追加、换盐冷请求和原盐重放，共 8 次。逐次核对设备命中、
新计算的 token 数、零外部命中和零抢占。同一完整输入的三次输出须逐 token 一致。

例如块长 64 时，预期两轮命中分别为 `[0,512,0,640]` 和 `[0,512,0,768]`。
两条同盐追加各自的 `rounds[].requests[1].graph_window` 必须同时有一次
PIECEWISE 长预填充和宽度 4 的 FULL 解码。按引擎预填充档位核对补齐长度，
例如 209→216 和 343→352。核对三位置的 MTP 验证数、接受数和总接受量。
保留原始服务日志，不能把其他请求的短预填充或图捕获记录计入窗口。
这项检查通过 `/v1/completions` 验证缓存命中后的计算和解码。
思考、工具调用、整模 G5 与 HumanEval 仍需分别执行。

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
每次启动的 `result.json` 中，`batch_invariance_env` 只记录上面两个开关的显式设置。
正式 G5 要求两份记录都是空对象。缺失记录、混用开关或以开启开关的诊断结果替代默认结果
均判失败。旧报告仅可用于历史比较。需要检查本地 FA 对结果的影响时，在单独的输出目录中
对两侧同时设置 `FA_BATCH_INVARIANCE_ENABLE=1`，并保留未设置的对照组。

如需定位同一输入的在线差异，另开窗口，在服务所在容器执行以下命令。
将完整的单条用户消息保存为 UTF-8 的 `prompt.txt`，`MODEL` 使用服务返回的模型 ID。
按原始请求选择是否传 `--thinking`。省略时保留模板默认设置。

```bash
python -m tools.vllm_chat_replay --port 8000 --model "$MODEL" \
  --prompt-file prompt.txt --thinking --max-tokens 16384 \
  --concurrency 8 --rounds 2 > replay.json
```

工具只连接本机，先发一次串行请求，再发两轮，每轮并发上限为 8。每次使用独立的
`cache_salt`。检查返回的模型、回执唯一性、token 数和停止原因。输出摘要中不保存
输入、正文、思考文本或 token 序列。请求失败、未正常停止、正文为空、token 序列
或正文有变化均返回非零。代码围栏奇偶只作辅助信息，不判断答案对错。
此结果只表示这些请求的观测值。实际混批使用上面的 Worker 探针判定。
先结束诊断并排空请求，再开启 HumanEval 的指标窗口。不得将重放结果并入计分。

含 GDN 层的模型在上游 v0.36.0 需要检查两处限制。
`QwenGatedDeltaNetAttention` 在批次不变模式下拒绝推测解码和 ReplaySSM。
去掉这两项后，初始化 KV 时仍会逐层检查 `supports_batch_invariance()`。
该版本的 `QwenGDNAttentionBackend` 返回 `current_platform.is_cuda()`，
HCU 不满足这一条件。设置 `FA_BATCH_INVARIANCE_ENABLE=1` 只影响本地 FA，
不能让 GDN 通过检查。

以实际层表和已安装的 Core 为准，先用普通模式验证 MTP3。去掉推测解码和
ReplaySSM 后，分别记录普通模式与批次不变模式的结果。对能启动的组合比较
eager 和默认图。若启动被拒绝，保留报错及检查所在的阶段，不计作图比较通过。
升级后应复核这两处判断，不要按模型名或卡型跳过所有 GDN 测试。

使用 `--compare-graphs --probe-logprobs` 时，在 Adapter 根目录指定一个模型的
配对报告（含 eager 和 default 两个子目录的那一级）。下面只比较共同前缀后的
首次分叉。差值是各自所选 token 相对另一侧所选 token 的对数概率优势。
零表示同分，缺少候选表示无法从前五名求差，均不改变 G5 结论。

```bash
read -r -p '配对目录中的 result.json 路径 ' REPORT
python - "$REPORT" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_bytes())
print("G5", report["gates"]["G5-graph"])
for item in report["token_differences"]:
    a, b = item["eager"], item["default"]
    print(item["prompt"], item["first_diff_token"])
    if a is None or b is None:
        print("different completion lengths")
        continue
    for mode, left, right in [("eager", a, b), ("default", b, a)]:
        scores = left["top_logprobs"]
        other = scores.get(right["token"])
        gap = "outside top 5" if other is None else scores[left["token"]] - other
        print(mode, repr(left["token"]), gap)
PY
```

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
- **版本核验**　L2 的 `summary.json` 必须记录 `packages.vllm`。已安装的
  `hcu-vllm-das-plugin` 与 Core 均须匹配 `ci/line_card.json` 中的
  `targets.vllm.version`。允许 `+dtk2610.torch2130` 等本地构建后缀。
  普通 L2 可以独立验收 Adapter，G5 专项要求 Plugin 在场。L1.5 使用上游清单指定的版本，
  在开始 pytest 前核对已安装组件。版本一致仍需分别核对构建来源和设备证据。
- **镜像与构建**　手动 G5 的构建和验收共用 `HCU_VLLM_CI_IMAGE`，留空时沿用
  同一套 Daily 选择逻辑。L0 在 `ubuntu-latest` 上独立运行。建议用受信镜像的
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
对这组单 DP、固定推测宽度的短请求，引擎日志给出预填充捕获尺寸时，
还要检查每条 PIECEWISE 的 `padded` 是否等于不小于 `tokens` 的最小捕获尺寸。
例如输入长度为 5 时，`[1,2,4,8]` 要求补到 8，`[1,2,5,8]` 则要求保持 5。
重放会从日志重新读取这组尺寸。FULL 使用独立解码尺寸，不套用此规则。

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
汇总必须提供 `packages.vllm`，并与 eager、默认图各自唯一的引擎启动行逐一匹配，
包括本地构建后缀。独立验收可不装 Plugin，已安装的 Plugin 必须通过同一目标版本检查。
默认沿用 L2 的 `/public/opendas/DL_DATA/llm-models`。如有不同，将 Actions 仓库变量
`HCU_VLLM_MODEL_ROOT` 设为对应子目录的父目录，如 `/models` 或 `/llm-models-qua`。
工作流在四卡池预留 0–3，复用 `tests/manifests/vllm_pp_mtp_v036.json`，
用 `--compare-graphs --probe-logprobs` 顺序执行 eager 和默认图模式。两次启动均要求 G1–G4、两个 PP
阶段和预热后 G2–G4 窗口内的 MTP3 草稿、接受总数与逐位置增量通过。
G5 要求默认图模式实际分派 FULL 和 PIECEWISE，并核对两次短输入响应。
汇总时按清单重建两条启动命令，对照各自的引擎配置、服务名和原始探针回执。
图窗口内预填充的长度和次数必须与两条原始输入对应，图窗口尾部的累计记录须能从日志复算。
回放得到的生成 token 用于判定一致性。top-5 概率差值另行记录。
未保存这些回执的历史报告不能直接作为新版验收结果。
Python 读取 API 进程的统计表。Rust 默认图任务自动追加
`--worker-extension-cls tools.vllm_graph_worker.GraphDispatchWorker`，
仅统计输出 rank 完成的 batch。服务正常启动或仅完成图捕获均不能通过 G5。
Rust 模型探针和 EvalScope 共用输出进程校验。输出 rank 按每组 `(PP - 1) × PCP × TP` 计算。
例如 PP2 × TP2 的输出来自 PP1、TP0，组内 rank 为 2。依据启动记录核对进程名、
PID、DP 及各并行维度，排除中途重启、伪报 rank 和其他进程拼接的记录。
必须从调度记录之外的启动日志确认进程身份，避免预热记录和后续探针同时指向错误进程。
核对解码指标时只接受活跃 DP 的记录。要求全体活跃时还须逐组有对应输出。
两次启动还要通过 `tools` 检查。用清单中的 Qwen3.6-35B-A3B 通用思考参数，
分别请求普通和流式自动工具调用。每次都要求思考用量有效、生成一次工具起始标记、
解析一次正确调用。起始标记 ID 来自当前权重的 `tokenizer.json`。
只记录计数和检查结果，不输出 token 序列、思考文本或函数参数。
工具请求安排在图和 MTP 计量窗口之后，避免将工具流量计入已有指标。
指定 Rust 时只传 `--tool-call-parser`，Core 0.36 的 Rust 前端会忽略
`--enable-auto-tool-choice`。Python 仍需这两个参数。复核历史 Rust 命令仅兼容
紧邻解析器前一次该开关，继续校验普通和流式两份实际工具调用回执。
单卡 Rust 默认使用进程内执行，和显式 `--distributed-executor-backend uni` 一样，
图统计应来自 `EngineCore`。指定 `--distributed-executor-backend mp` 且未开启 EP 时，
用装模或图捕获日志核对唯一的 `Worker` PID。调度行本身不能用于证明进程身份。
模型探针和 EvalScope 共享校验逻辑，多卡仍核对进程名中的并行坐标。
在任务附件的 `workflow-summary.json` 和对应模型的 `eager/result.json`、
`default/result.json` 查看结果。这是 L2 冒烟测试，HumanEval 32 题精度需独立验收。

### TP4 BF16 归约诊断

遇到 eager 和默认图输出不一致，先从日志确认实际通信后端和输入补齐长度。
停止本次测试服务并确认四卡空闲后，在相同运行环境的 Adapter 源码根目录执行。
前两条关闭自定义归约，分别隔离 PyNCCL 和官方固定顺序归约。第三条单独验证
Adapter 的 AITER AllReduce。按模型调整隐藏维度。

```bash
python -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m tools.vllm_tp_reduction --hidden-size 2560 --rounds 8

VLLM_BATCH_INVARIANT=1 python -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m tools.vllm_tp_reduction --hidden-size 2560 --rounds 8

HCU_AITER_AR=1 python -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m tools.vllm_tp_reduction --backend aiter --hidden-size 2560 --rounds 8
```

仅 AITER 专项指定 `HCU_AITER_AR=1`，不能同时开启 `VLLM_BATCH_INVARIANT=1`。
普通 TP AllReduce 启用后默认只把不超过 8 MiB 的输入送给 AITER 判断，
常规服务省略 `AITER_AR_MAX_SIZE_MB`。它是供应商配置，显式设置会改变其准入上限。
保留原生拓扑、精度和布局检查。超出分发上限时继续沿用官方回退链。
总控 `VLLM_HCU_USE_CUSTOM_OPS=0`、`HCU_DISABLE_OPS=aiter_ar` 或
`VLLM_ROCM_USE_AITER_CUSTOM_AR=0` 均可否决启用。MoE 后端与 TP 归约独立。
双卡封装探针仅检查准入和已准入输入的结果。超过上限时只记录拒绝。

```bash
HCU_AITER_AR=1 python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tools.vllm_ar_probe --adapter
```

实际 TP 通信使用 `--check-boundary`。以下四组分别验证正常启用、Core 显式禁用、
子开关禁用和总控禁用。每个 rank 在 8 MiB、上下各 16 字节分别记录一次 eager、
三次预热、一次捕获的通信调用，并用变化的输入重放图。启用组前两档应选
AITER，超过上限使用 PyNCCL。其余三组全部走 PyNCCL。所有组都要求 BF16 结果逐值一致。

```bash
HCU_AITER_AR=1 python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tools.vllm_tp_reduction --check-boundary --backend aiter --rounds 4
HCU_AITER_AR=1 python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tools.vllm_tp_reduction --check-boundary --backend default --rounds 4
HCU_AITER_AR=1 VLLM_ROCM_USE_AITER_CUSTOM_AR=0 python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tools.vllm_tp_reduction --check-boundary --backend veto --rounds 4
HCU_AITER_AR=1 VLLM_HCU_USE_CUSTOM_OPS=0 python -B -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m tools.vllm_tp_reduction --check-boundary --backend veto --rounds 4
```

四卡 `tools.vllm_tp_reduction` 的判定如下。
检查 `TP_REDUCTION` 行中的后端、四个 rank 的调用数、重放次数及比较元素数。
AITER 组要求 `backend=AITER_CUSTOM`，每个 rank 的 `pynccl_calls` 均为 0。
总控或算子关闭、通信器不可用、未实际调用或回退均不能计为通过。
三组均使用合成 BF16 输入，要求数值在误差界内、各 rank 输出一致、
同尺寸重放一致、替换尾行不影响前五行。
`shape_invariant` 单独报告 5 行和补齐到 8 行时前五行是否逐位相同。
PyNCCL 组允许跨尺寸舍入差异，固定顺序和 AITER 两组要求逐位一致。
vLLM 0.36 禁止在带 GDN_ATTN 的投机解码或 ReplaySSM 服务上开启批次不变。
算子形状不变不能替代整模 G5。保留默认组的逐 token 结论，切换后端时另跑整模对照。

#### 前缀命中与冷启动的归约对照

长文命中前缀后若输出变化，先从真实调度记录取冷启动最后一块的行数、命中后
补齐行数和有效行数。TP2/4/8 可用 `--prefill-rows COLD PADDED LIVE` 比较冷块
末尾与命中块开头的相同有效输入，要求 `0 < LIVE < PADDED < COLD`。
下面以 120098 个输入 token、2048 行分块、命中 120064 个 token、补齐到 40 行为例。

```bash
python -B -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tools.vllm_tp_reduction --hidden-size 3072 --prefill-rows 1314 40 34 --rounds 2
VLLM_BATCH_INVARIANT=1 python -B -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m tools.vllm_tp_reduction --hidden-size 3072 --prefill-rows 1314 40 34 --rounds 2
```

此专项在所有后端严格检查 `shape_invariant`。若仅这项失败，分别检查
`eager_cold_vs_hit` 和 `graph_cold_vs_hit` 的差异数。BF16 在舍入界内仍可能
跨尺寸不一致。记录实际后端，用同一服务配置另测整模，保留默认组结果。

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
每次运行前后核对权重和 tokenizer 字节摘要。控制进程隐藏设备，仅三个独立的 HCU 引擎加载模型。

手动 CI 和 nightly 共用 `--bf16-switch`。关闭组是 BF16 基线，开启组和默认组
分别对照基线，六条请求的 24 个生成位置均须返回相同的贪心 token。
Top20 按 token ID 对齐，最大 logprob 差值上限沿用 0.15。一侧未返回的候选以
该侧第 20 名的分数为上界，只计算能确定的最小差距。分数比较截止到首个分歧位置，
含该位置。任一 token 不同就判失败，后续的相同 token 不能抵消分歧。
三组相同只说明开关一致性，模型正确性仍由 L2 等独立测试验证。

`engine-*.json` 保存 token、Top20、调度名称和次数。`comparison.json`
记录每条输入的首个分歧位置（从 0 开始）、相同 token 数和最大分数差异。
只有实际模型和输出头均为 BF16、三组证据齐全的 `vllm-bf16-switch-top20-v1`
报告能用于此项验收。旧 CPU FP32 对照仍可用下列命令单独诊断，结果不计入 CI。
以下命令假设已分配 0 号卡，模型位于默认根目录，输出目录须为全新目录。

```bash
mkdir -p results/cpu-reference
HCU_ADAPTER_HOST=none VLLM_PLUGINS=none HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  python3 -m tools.vllm_numerics --device 0 --out results/cpu-reference
```

独立探针在模型采样结束后直接调用 `QuantFP8.forward_cuda`，检查有符号输入
的量化类型、逐行 scale、反量化误差和桥内命中计数增量。三行输入的分布和幅值
各不相同，预期 scale 取该行绝对值最大值除以平台 FP8 上限，再按 Core 的最小
scale 截断。关闭时预期走 Core，开启及当前默认配置
各应命中 LightOp 一次。缺少 LightOp、异常回退或禁用后误调用均会标红。
探针结果与模型调度分列，不能据此推断 BF16 模型或其他后端使用了 FP8。
工作流和飞书同时复核策略版本、有效配置、开关差异和算子证据。缺失、
超限或判定矛盾均标红。SGLang 的精度策略保持不变。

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

### MR 实测版本预检

每个节点都在实际服务环境里执行，使用与服务相同的解释器、工作目录和搜索路径。
先核对 `command -v vllm` 及其首行解释器。将 `A_SHA`、`P_SHA` 设为已确认包含目标
修复的两仓完整提交号，`A_SRC`、`P_SRC` 指向从对应提交 `git archive` 解出的两个干净目录。
`A_WHL`、`P_WHL` 是安装时用的两个 wheel 的绝对路径。预检失败就停止该组。

```bash
set -e
command -v vllm
head -n 1 "$(command -v vllm)"
python "$A_SRC/tools/vllm_runtime_versions.py" \
  --adapter-source "$A_SRC" --adapter-commit "$A_SHA" --adapter-wheel "$A_WHL" \
  --plugin-source "$P_SRC" --plugin-commit "$P_SHA" --plugin-wheel "$P_WHL" \
  > runtime-origin.json
```

预检比对归档、wheel 和安装目录的 Python 文件，核对导入路径、分发版本和已有的
提交戳，记录 wheel 摘要、Core 路径和版本。归档与提交的对应关系由构建方保证。
原生库、设备架构和退出仍要单独验证。用例控制器也会拒绝外部 `PYTHONPATH`
遮蔽虚拟环境中安装的 Adapter、Plugin 或启动钩子。复用环境前重新核验。

### Rust 前端与语言层 Attention

在同一张空闲卡上顺序执行。第一组使用 eager，第二组保留默认图配置。
只有 `rust-triton` 进入默认清单，其余三项需显式点选。每组都校验实际前端、
BF16 和 EngineCore 或 Worker 记录的语言层后端。仅出现视觉层 FA 或安装了
FlashAttention 包不能证明语言层使用了 FA。图捕获不代表某次请求实际命中 FULL。

```bash
python -m tools.vllm_model_suite rust-triton rust-flash --manifest tests/manifests/vllm_hcu_v036.json --model-root /model --devices 0 --out results/rust-eager
python -m tools.vllm_model_suite rust-triton-graph rust-flash-graph --manifest tests/manifests/vllm_hcu_v036.json --model-root /model --devices 0 --out results/rust-graph
```

<a id="rust-path-check"></a>

#### Rust 误判纯文本模型时先检查路径

0.36 锁定的 [Qwen3-VL 处理器](https://github.com/smg-project/smg/blob/f23bf087be275375580718c57067d5ad5e66fc49/crates/multimodal/src/registry/qwen3_vl.rs)
会在模型标识中同时匹配 `qwen3` 和 `vl`。传入本地路径时，父目录中的
`vllm` 也可能命中。若纯文本权重缺少图像和视频占位符，用以下命令隔离路径因素。
在同一终端依次运行，服务就绪后按 Ctrl+C 再执行下一条。使用未占用的本机端口。

```bash
model=/llm-models/vllm-w8a8-models/Qwen3-32B.w8a8
rs=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("vllm").origin).with_name("vllm-rs"))')
probe=$(mktemp -d /tmp/render.XXXXXXXX)
mkdir "$probe/vllm" "$probe/plain"
ln -s "$model" "$probe/vllm/Qwen3-32B.w8a8"
ln -s "$model" "$probe/plain/Qwen3-32B.w8a8"
"$rs" render "$probe/vllm/Qwen3-32B.w8a8" --host 127.0.0.1 --port 19487
"$rs" render "$probe/plain/Qwen3-32B.w8a8" --host 127.0.0.1 --port 19487
```

第一条报缺少占位符、第二条就绪时，保留原权重并使用不触发误判的路径。
只有确认模型本身仅支持文本时，才可在原路径上加 `--language-model-only`。
渲染不启动推理引擎，仍须单独验证服务请求和图调度。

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

### 合入前验证完整 vLLM L2

在已包含此入口的受信任分支上打开 `pr-hcu-test.yml`，选择 `vllm-l2` 并填写 PR 号。
任务复用本轮 L0 和构建所验证的合并提交、源码树与 wheel。使用现有 L2 默认模型，
每个模型分别启动 eager 与默认图服务，核对启动、生成、精度、长文、图回放及
逐 token 的 logprobs 探针。保留每个模型两次运行的 `result.json` 和 `server.log`。
单模型的 `vllm-observe` 只提供该次运行的观测数据。

```bash
gh workflow run pr-hcu-test.yml --repo HYGON-AI/adapter-das --ref main \
  -f pr-number="$PR_NUMBER" -f lane=vllm-l2
```

### 在两个 TP2 服务之间复用预加载权重

上游 L1.5 双卡清单检查异常退出与同组清理。另在 `pr-hcu-test.yml` 手动选择
`vllm-preload`，验证真实权重映射。该任务在四卡运行器上只用 0、1 两张预留卡。
Actions 与 L2 共用 `HCU_VLLM_MODEL_ROOT`。依次检查根目录下的 `Qwen3-8B` 和
`qwen3/Qwen3-8B`。跳过完全为空的普通占位目录。共享默认挂载和本地默认挂载
`/models` 互为兼容路径，当前挂载两种布局均未找到时再检查另一处。自定义根目录保持隔离。
符号链接或含有文件的目录仍须就地通过校验，禁止用其他模型替代。
Mooncake 默认使用同一规则。指定 `--model` 或 `HCU_MOONCAKE_MODEL` 时使用给出的完整模型路径。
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

- 在启动和复核报告时均按版本清单检查 vLLM 和已安装的 Plugin。允许仅安装 Adapter。
  客户端设置 `--max-num-seqs 64`，短答验证不代表实测了 64 路并发。
- `daemon.log` 的 READY 进程和套接字目录与本次启动一致，两个 rank 分别监听设备 UUID
  对应的套接字。守护进程在两轮请求与客户端退出后均保持健康，套接字标识不变。
  Core 对每个 rank 只记录首次导出。多个张量可能共享一块存储，不能直接比较两种计数。
- `client1.log`、`client2.log` 分别含 TP0 与 TP1 的 `via zero-copy sharing` 记录。
  两轮 worker 进程独立，同一 rank 的张量数相等，短算术回答正确且一致。核对服务 PID、
  别名、端口、模型、精度、TP 和 IPC 配置。客户端须正常退出，检查原始日志中的强杀、
  绑定泄漏与设备故障。只对守护进程允许预期的 SIGTERM 退出码。
- 停止 `vllm preload` 时先给主管进程发送一次 SIGTERM。Core 负责逐个通知目标进程，
  处理尚未完成的权重复制并等待子进程退出。不要先给整个进程组发信号，重复的 SIGTERM
  可能在 Python 退出回调中触发第二次 SystemExit。日志出现退出回调异常时，即使主管
  进程返回 143 也判失败。控制器仅在异常或超时时清理本次拥有的进程组。
- Actions 在 `results/vllm-preload/workflow-summary.json` 写入复核结果。缺少日志、
  回退到磁盘、进程异常或汇总与日志不符均判失败。此项只验证权重复用与短答，
  模型精度和双图调度另按对应门槛验收。

### 预热耗尽生成预算

当预热已经收到完整 HTTP 回复但 `finish_reason=length` 时，`errors.warmup` 记录截断原因，
`gates.warmup` 和总结果均为 FAIL。服务仍存活时，继续检查后续请求并执行正常退出，
后续通过不能抵消预热失败。MTP 指标的起点仍在预热之后。该处理不适用于网络超时或进程退出。

### 自动选择可扩展 KV 缓存

以下两个用例由测试人员按名称选择。它们都保留 Core 的自动选择和默认图模式。
在有两张空闲卡、支持 VMM 的环境中先运行第一条。第二条只用于能复现地址
预留不足的运行时。此处的 2048 是 gfx936 测试容器的故障注入值，其他环境
需先确认驱动是否支持该设置。不要将它加入服务默认配置。

```bash
python -m tools.vllm_model_suite q3-8b-vmm-auto --devices 0,1 \
  --manifest tests/manifests/vllm_autofit_v036.json --model-root /model --out results/vmm-auto

HSA_VMEM_POOL_SIZE=2048 python -m tools.vllm_model_suite q3-8b-vmm-fallback --devices 0,1 \
  --manifest tests/manifests/vllm_autofit_v036.json --model-root /model --out results/vmm-fallback
```

`expected_kv_allocation` 只声明预期行为。扩容成功需要逐个核对工作进程和块数。
地址不足的场景需要 Core 输出对应回退原因且没有扩容记录，两者都要完成请求验证。
显式指定 `extensible_kv` 为 true 或 false 则分别传入开启或关闭参数，
不与自动选择的预期混用。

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

### 双机检查点索引复核

默认扫描拒绝与分片头不符的 `weight_map` 和 `metadata.total_size`。先确认
两端的模型来源和版本。若扫描失败，只在下列两种情况之一导出独立索引。

- `scale-index` 只处理同片旧名 `.scale` 与实际名称 `.weight_scale_inv` 的一一映射。
  其余键、分片和声明的字节数必须完全匹配。
- `header-index` 适用于量化或重新分片后索引仍记录旧文件位置或旧载荷大小的情况。
  所有张量名和分片文件名集合必须分别一致。按真实分片头更新位置和已有的总字节数，
  保留其他元数据。若索引多列了某个尺度，即使对应权重是 BF16，也应停止并核对来源。

两种操作都不转换数据，不处理重复张量、缺失分片或截断，也不连用。

以下步骤适用于只有一层目录的模型。两台机器分别在 Adapter 仓库根目录中
执行。将 `MODEL` 设为本机原始目录的绝对路径，保留已有索引及所有权重。
在空目录内建立链接，启动服务时使用输出的 `VIEW` 路径。

```bash
python -S -m tools.vllm_pd_checkpoint scan "$MODEL"
```

确认原因后执行下列命令。若只有同片比例因子旧名的问题，将 `header-index`
替换为 `scale-index`。不要将输出重定向到原模型目录。

```bash
set -eu
VIEW=$(mktemp -d)
INDEX=model.safetensors.index.json
python -S -m tools.vllm_pd_checkpoint header-index "$MODEL" > "$VIEW/$INDEX"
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
