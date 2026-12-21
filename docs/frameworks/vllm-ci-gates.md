# vLLM L1.5 上游门禁与 L2 模型验收

入口全部归 Adapter，不修改 Core、Plugin 或上游测试。L1 宿主契约、L1.5 组件数值、L2 真实模型分别留证。

## L1 设备用例

单卡 BW1100 车道从 `cpu_contracts.json` 的 `gpu` 分类自动选取
`tests/kernels/test_vllm_*.py`，与宿主套件一样逐文件启动新解释器。
仅把适用于该设备且不需要显式启用 Plugin 的用例放入此组。
每个设备文件必须执行至少一个测试，全部节点通过；空收集、跳过、xfail、
xpass、过滤、超时或缺少执行统计均记 FAIL。传统宿主套件可按条件跳过，
没有通过节点时记 EMPTY。夜间 observe 保留失败记录，PR 沿用原阻断策略。
本地用 `python -m tools.vllm_lane` 查看清单，`bash ci/vllm_host_lane.sh 0` 执行。

## L1.5

`tests/manifests/vllm_l15_v033.json` 绑定官方 v0.33.0 commit `4ba787ec9959e566d3b587a796dff07673324da5`。首批 20 个精确节点覆盖激活 4、RMSNorm 8、RoPE 4、KV cache 4，包含 FP16/BF16、残差、非连续输入及 FP8 cache。

另加 18 个 observe 节点，覆盖 Dense HND 缓存、MLA 非等长序列与偏移、
MoE 无效和非本地专家、FP8 分组量化及 Mamba 带 padding 的状态更新。
其中 MLA、MoE、FP8 三组设置 `check_fallback: true`，分别以未设置总控和
`VLLM_HCU_USE_CUSTOM_OPS=0` 的新进程运行相同节点，后者单独留存
`-fallback` 日志和结果。两次各自执行原上游断言，不证明特定 vendor 算子命中。
共 38 个唯一节点、50 次调用；真卡确认后才能升级为 blocking。

测试、配置及 conftest 有 SHA256 绑定，执行前后均校验；tracked 上游源码修改会被拒绝。上游只提供原始 tests 和 fixtures，运行时仍加载安装版 DTK Core，不把 upstream/vllm 加入模块路径。每组独立进程，记录版本、路径、架构、精确节点、argv、JSON、JUnit 和原始日志。

组件用例直接构造 `VllmConfig`，不会进入服务/Worker 的初始化入口。门禁在 pytest 配置阶段先调用官方 `vllm.plugins.load_general_plugins()`，确保公开插件生命周期早于上游 fixture；初始化错误直接使该组失败，不关闭 Adapter 的健康检查。

```bash
git clone --depth 1 --branch v0.33.0 https://github.com/vllm-project/vllm.git /tmp/vllm-upstream-v033
python -m pip install --no-deps tblib
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v033 --collect-only --out results/vllm-l15-collect

# 设备必须已保留给本任务并且空闲。
python -m tools.hcu_ci_preflight --devices 0
HIP_VISIBLE_DEVICES=0 python -m tools.vllm_upstream_gate \
  --up-tree /tmp/vllm-upstream-v033 --out results/vllm-l15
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

## CI 与通知

共用作业是 `.github/workflows/vllm-validation.yml`。PR 复用 build 车道的配对 wheel，先核对完整 Git tree（包含 native/sgl_kernel），再核对 Adapter 源码与安装文件逐字节一致；nightly 从相同触发 commit 构建并安装配对 wheel。不能只装纯 Python Adapter 而忽略 native kernel 互锁。

- PR 的 `vllm/ci-vllm/ci-all` 标签选择 L1 与 L1.5；L2 延续 nightly/手动策略，不挂常规 MR。
- Nightly 新增 `vllm-l15` 和 `vllm-l2`；手动 `hosts=vllm` 可只跑 vLLM，`vllm_l2_models=q25-05b` 可先验收小模型。
- L1.5 使用既有单卡 runner，L2 使用既有四卡 runner 池；首批 TP1 配方只用显式设备 0。
- `results/vllm-*/` 上传原始证据，通知按框架和层级展示；observe 的 FAIL 不会被 job success 掩盖。

CPU 回归验证控制器、HTTP 替身和进程生命周期。设备算子、模型准确率及性能的通过证据须来自相应硬件运行。

Qwen3 MoE 的真实 L2 另揭示一处宿主资格差异：旧 Core 的 LL BF16 router 预热仅凭 SM capability 和 CUTLASS 可导入就进入 CUDA-only JIT，而正常 GateLinear 前向已经要求 CUDA 后端。Adapter 在已核对的 v0.33 HCU 接口上修正该 kernel 的 `is_available()`，保留函数对象与已缓存别名；其他预热、通用 capability、共享 vendor cache 及 ROCm/Triton 前向不变。未知或已修复的 Core 接口保留原实现。这不是通过安装 quack 或关闭整个预热来跳过问题。

## 可选的单卡与双卡验收

在 `HCU MR CI (K8s)` 选择 workflow_dispatch 的对应 lane，可指定 PR 编号。
由公共 build 生成配套 wheel，验证任务按 build 输出的提交和 Git 树检出，
复用 vLLM 安装流程核验包来源及版本互锁。仅跑 vLLM 时无需解析 SGLang tag。
双卡通信在四卡池显式使用 0,1，模型就绪和小模型观察各申请单卡。
PR 的 vLLM 验证要求 L0 和构建检出相同提交。若两次检出之间 PR 有更新，任务会报错，需基于新提交重新运行。
这些扩展任务只由手动入口选择，常规标签和 SGLang 车道保持原有测试范围。

也可在已准备好 vLLM、DTK、Adapter 和 native wheel 的环境执行脚本。使用调度器
实际预留的物理卡号，输出目录必须是新目录。执行前检查设备，禁止自动换卡。
各任务只读取本地资源，结果与日志保存到本次输出目录。已安装的 native wheel
须与待测 checkout 配套，Python 源码从当前 checkout 导入。

| suite | 所需设备 | 验收内容 |
| --- | --- | --- |
| `vllm-comm` | 同节点两卡 | 两个总控值各启动一次 torchrun。AllGather 和 AllReduce 执行 eager 与三次变输入回放。显式 DeepEP LL 在两个设置下都需要 ABI 桥，检查 8 行与 3 行输入的专家计数和 BF16/FP8 回传。按 rank、行数与通信精度分别使用固定种子生成符号。每 128 通道一组，幅值取 1、1/2、1/4 或 1/8。前三行的幅值组合可区分全部 32 组，用来检查分组缩放因子错位。两路专家分别返回 x 和 −x，按 0.75 和 0.25 加权后应为 0.5x。 |
| `vllm-readiness` | 单卡 | 离线构造 Qwen3、Qwen3 MoE、DeepSeek V3 MLA、Qwen3 Next 纯 GDN 层与混合层。每个配置在独立进程分别启动 eager 和 FULL_DECODE_ONLY，校验捕获计数、单请求和混合长度双请求生成、模式间 token 一致性。 |
| `vllm-observe` | 单卡 | 对本地模型执行 L2 四门，追加固定算术题、交替后缀的长短请求和可选 GSM8K。默认使用 q25-05b，模型 ID 由 HCU_VLLM_MODEL_ID 选择。 |

```bash
HCU_GPU_IDS=0,1 OUTPUT_DIR=results/comm-1 bash ci/vllm_extended.sh vllm-comm
HCU_GPU_IDS=0 OUTPUT_DIR=results/engine-1 bash ci/vllm_extended.sh vllm-readiness
HCU_GPU_IDS=0 OUTPUT_DIR=results/base bash ci/vllm_extended.sh vllm-observe
HCU_GPU_IDS=0 HCU_VLLM_BASELINE=results/base OUTPUT_DIR=results/candidate \
  bash ci/vllm_extended.sh vllm-observe
```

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
分数和耗时只留档，不对常规 PR 设阈值。随机权重只检查启动、捕获和生成，
不证明模型精度、指定算子命中或实际回放次数。
