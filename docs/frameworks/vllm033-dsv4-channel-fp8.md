# DeepSeek-V4-Flash-0731 Channel-FP8：候选边界

## 当前 Core 零修改组合的提交记录

2026-12-12原命令新服务在13:44 ready，主/草稿FULL Graph完成。
思考解析、工具调用、prefix冷热标识符一致及投机探针通过。
本次完整HumanEval隔离评分157/164，Single-sample Pass@1=95.7317073171%。
七题达到原定30000-token预算且无最终代码：/32、/76、/116、/127、/130、/134、/145。
保留全部失败与生成/协调退出码1，不冒称无截断或评测退出0。
此前157/164、六题截断是含Core补丁的另一组合，不作为本次证据。

本次按用户提交授权交付代码审核分支；同协议v0.28对照仍未完成，
不宣称精度持平、无回退或全部发布门禁通过。Core源码零修改。
提交的Python实现/测试与本次评测冻结快照一致，生成前后三仓内容哈希无变化。
组合CPU回归252 passed、380 subtests passed、4 skipped；首批特性中间态37项CPU通过。
固定Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`、Adapter基线
`d83d04a7acae9f640575aa5546894620dc2366f8`、Plugin基线
`9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8`。

## 历史失败与组件适配边界

本候选面向真正 gfx938、TP1/DP8/EP、PCP1/DCP1；不改变平台架构身份。
Core保持源码零修改；只提交Adapter/Plugin。新组合CPU115项通过，扩展回归
190 passed、375 subtests passed、4 skipped（需要设备的context-KV用例）。
13:09启动的原命令服务在Core原生UVA固定主存分配处OOM，未ready；本任务八卡已释放。
随后其他任务占卡，同协议28基线尚待执行。本文后半段旧服务/精度记录属于此前含Core差量的候选。
后续对齐Plugin目标分支后的组合回归252 passed、380 subtests passed、4 skipped。
28旧包已尝试原命令，但在DSpark草稿scale加载处KeyError，未ready、无精度分数。

Core零修改的新C4委托已通过16组设备数值/变输入Graph断言（NORMAL布局、64个heads、
next_n=1/3、两种页大小、逐行/逐序列长度，包含完整indexer top-k链）；断言直接复用
未修改的Core测试文件。证据：`run/core-zero-20261212/c4-numeric-graph-2.json`。
首轮pipeline失败源于组件fixture没有model_config，后只补测试命名空间的非模型fixture，
未改Core测试断言、产品准入或任何数学；原失败保留在同目录。

- `bridges/vllm_all2all.py` 发布 dotted manager/communicator 类；重复同 owner 幂等，
  外来 owner 拒绝。经官方`get_device_communicator_cls`接线，未注册后端保留原平台类；
  具体DeepEP HT/LL和自定义communicator属于Plugin。
- `features/dsa/deepseek_v4_indexer.py` 只接 hidden4096、64×128 index heads、
  top-k512 的 V4 C4。保留 Core compressor、cache、metadata、logits 和 top-k。
  复用相邻候选 `338e7a717056a4e278ee06e051fccb3b6550d37a` 的接线方法，
  不能照搬其 TP8 准入。
- C4 路由经已有 `HcuV41IndexerBase` 的独立分支，不替换 V41、GLM 或 HY4。
  `HCU_DISABLE_OPS=vllm_sparse_indexer` 保留；构造后修改需重启。
- C4的Core packed-cache Triton decode实际使用二维reduced logits。Adapter注册独立
  `hcu_dsv4_c4_sparse_indexer`，只在私有函数命名空间委托官方NORMAL读取及reduced
  profile workspace；原字节码、全局Core函数及gfx942/gfx950标记均不变。
  不写回Core、不伪装架构；公开compile factor绑定桥和未修改的Core算子源文件。

2026-12-12 nmz10 的开发 overlay 记录：Adapter C4/注册 CPU 18 项通过；
Core paged-MQA 的 kernel/fallback NORMAL、next_n=1/3/8、变页/变输入 Graph
及 profile 合计49项通过。真实 profile 对照为8行 query：基线2GiB，候选32MiB。
这些不覆盖整模型 DP8 传输、prefill、长上下文、独立安装态或 HumanEval。

整模首次启动在部分 rank 的 V2 RequestState pinned-host 分配处 OOM；独立八卡
pinned-host/RCCL 探针通过，原因未闭环。不得以降低上下文/并发或切换 runner 绕过。

2026-12-12 第七次原参数DP8/EP服务完成主/草稿FULL Graph、HTTP200和正确的1+1
生成，launcher退出0，八卡回到2MiB。证据：模型工程
`run/serve-20261212_031321-112853/`；源码Python搭配已安装native，不是独立安装态。
后续服务未复现历史pinned-host OOM，不代表已证明该间歇性问题消除。

第八次独立原命令复验启动成功、169个chat请求HTTP200，完整HumanEval实测157/164
（95.73%）：6题思考截断无最终代码、1题答案失败。协议temperature0/top_p1/seed42、
max_tokens30000、并发8，所有失败保留；输出错误使评测退出1，非服务崩溃。
精度报告位于工程`run/accuracy-20261212_033726-275806/generation/report.json`。
用户已要求与同协议28基线比较差值，不另设绝对精度线；目前无基线实测分数，
不能宣称精度验收通过。该历史运行结束时八卡已释放至2MiB。

同日补充双仓 Python wheel 的离线构建和私有 venv 安装检查：Adapter 的379个
Python文件与候选源码逐字节一致，安装态 all-to-all 注册桥和 Plugin lazy extension
可导入；框架未被提前导入，未使用GPU、未修改共享环境。证据位于工程
`run/release-wheels-20261212_123500/report.json`。
该检查复用系统依赖并使用`--no-deps`，不覆盖依赖解析、native重编译或安装态起服务，
不能据此关闭完整安装态门禁。


## 当前启动命令与评测复现

保留用户命令。工程仅增加localhost、8218端口、default_model服务名及
离线权重映射；不降低KV精度、不关闭prefix/Graph/async/DSpark或缩小原并发。

```bash
export VLLM_ENGINE_READY_TIMEOUT_S=7200
vllm serve hygon/DeepSeek-V4-Flash-0731-Channel-FP8-w8a8 \
  --trust-remote-code \
  --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":2}' \
  --gpu-memory-utilization 0.85 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --distributed-executor-backend mp \
  --tokenizer-mode deepseek_v4 \
  --all2all-backend deepep_auto \
  --moe-backend deep_gemm \
  --kv-cache-dtype fp8_e4m3 \
  --block-size 256 \
  --enable-prefix-caching \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --reasoning-config '{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}' \
  --default-chat-template-kwargs '{"reasoning_effort":"low"}' \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --max-model-len -1
```

评测为完整164题、每题一份回答，batch8、seed42、temperature0、top_p1、
max_tokens30000、reasoning_effort=low，保留原EvalScope1.15.1代码提取/评分语义。
生成只采集响应；代码执行必须在nmz10宿主调用现有隔离Docker评分入口，
无网络、非root、只读rootfs、无GPU挂载、限制CPU/内存/PID，单题4秒。
先设置VLLM_SERVICE_RUN为对应服务目录，再执行原nuhup-acc.sh --foreground；
之后执行tool/score_humaneval_docker.sh和tool/aggregate_humaneval.py。
生成退出1也须保留全部164份样本并如实评分，不删除截断题。

工程根目录：
`/public/home/gaofang/gf_proj/vllm033-update/vllm033-DeepSeek-V4-Flash-0731-Channel-FP8-w8a8`。

- 服务与功能：`run/serve-20261212_133330-297544/`。
- 本次完整评分：`run/accuracy-20261212_134427-376949/generation/report.json`。
- 组合CPU：`run/core-zero-20261212/cpu-integrated-upstream.log`。
- C4设备：`run/core-zero-20261212/c4-numeric-graph-2.json`。
- 原始失败、七题截断、历史OOM及28草稿scale加载失败均保留。
- 评分报告SHA256：`2ad23d9c0f2a8420e80c4f22e9c2faefd3d10972578f6d953e0f1feeb4b5c790`。
- 生成后源码清单SHA256：`13777b9605e24f34ebdd5df4a65df3c43a027a6053ee7feb5e1d3c2fa366347f`。

验证使用开发源码overlay及已有native库。私有wheel打包/安装归属检查已通过，
不冒称native重编译、独立安装态起服务或依赖解析通过。自动适配1M上下文不等于
实测1M边界。未证明其他硬件/拓扑或整模型性能提升。回退须在新进程撤销配套特性，
不得在线替换manager、草稿通信器或权重布局。本次实现与整理使用AI辅助。
