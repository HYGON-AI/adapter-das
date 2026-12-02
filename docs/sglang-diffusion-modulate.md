# SGLang diffusion modulation 的 HCU 适配

适配上游已有 `x * (1 + scale) + shift`。SGLang bridge 调用
`hcu_adapter.diffusion_modulate.install`；实现位于
`sgl_kernel/modulate_scale_shift_triton.py`。
仅 HIP 安装；通过原 custom op 的 JIT launcher 提供 HCU 实现，保留 schema、
fake handler 和上游 BitExactFusionGate。能力判断绑定在原定义模块，并同步
已导入别名。重复安装不重复包装，其他设备及不支持输入保留当前原路径。
compile tracing 不启用融合；forward 不打印日志。不包含 RMSNorm 融合。

## 算子验证

在 gfx936 容器内执行 `python -m pytest tests/kernels/test_diffusion_modulate.py -q`，
专项 GPU 测试显式设置 `HCU_ADAPTER_RUN_GPU_TESTS=1`：7 passed，10 subtests passed。
覆盖 BF16/FP16 随机与尾块、多 batch、特殊存储位型、回退、变输入 Graph，
以及实际 custom op 与 LTX-2 模型 helper 的融合命中和 gate verified。
重复安装保留 custom op 对象与能力判断对象；compile guard 保留原路径。
另在 HOSTnone 独立进程先缓存真实上游函数别名，再显式安装 adapter，验证
别名同步、实际 custom op 分发、模型 gate 与逐位输出通过。
Adapter L0 通过，保留已有 bare-environ 等警告。完整视频耗时见历史基准。

BW1101 96G（gfx938）实测通过 7 项测试和 10 个子测试，覆盖 BF16/FP16
数值与存储舍入、Graph replay、custom op 和 LTX-2 调用点。测试采用
PyTorch 2.13.0、HIP 7.2.26365、Triton 3.7.0、SGLang `baa9befa3815`、
adapter `bbdaf33480d3` 和 `SGLANG_DIFFUSION_PLATFORM_OVERRIDE=rocm`，
仅在测试进程放开架构判断。快路径现允许 gfx936 和 gfx938。

## 历史性能基准

以下结果来自 2026-11-26 的 gfx936 实验，当前实现的复验范围见算子验证。

当时的 Triton kernel 执行 `x * (1 + scale) + shift`，显式保留加一、乘法和加 shift 后三次存储
dtype 舍入，关闭浮点融合。只在实际输入设备为 gfx936、BF16/FP16、连续
`x[B,T,D]` 与同设备同 dtype 的 `scale/shift[B,D]`、16 字节对齐、
D 为 8 的倍数、非空且元素数不超过 `2**31` 时选择。其他输入及非目标平台调用当前 original。
compile tracing 保留上游表达式，避免把该链变成不透明算子；CG 继续遵守
上游 gate 的首次验证限制。运行时路径不新增日志。

上游 gate 仍在首次符合条件的 eager 调用中使用 `torch.equal` 对拍，
通过后直接使用新 kernel，失配或异常使用参考输出并永久禁用该 gate。
这里仅融合调制，不包含 RMSNorm 的归约。

在现有容器 gfx936 组合环境，6 项专项测试通过：CPU fallback、compile
guard、BF16/FP16 随机及多 batch/尾块、全部 65536 种输入存储位型与
特殊 scale/shift、非法 layout/dtype/device/alignment 回退、变输入 CG replay。
NaN 比较位置；非 NaN 输出比较原始 16 位存储，包含正负零。首次 gate、
失配/异常回退、实际注册分发、未验证/已验证 gate 的 Graph 与 compile 基线对拍均通过。
compile 对拍基准为原路径 compile；该探针的 compile 与 eager 最大绝对差为
0.0078125，不宣称二者逐位一致。

同一张 BW1000 上顺序测试 baseline/candidate，LTX-2.5 distilled、FP8 W8A16
DiT 与 duration_head 常驻，text_encoder/connectors/vae/audio_vae/vocoder
component-offload；960×544、121 帧/24fps、8 steps、CFG1、Exact，
compile/CG/DiT cache 关闭。两组各排除一次含 profiler 的预热，再各测 3 次：

| 口径 | 原路径 | HCU 融合 |
|---|---:|---:|
| 请求 inference_time 均值 | 16.796 s | 16.435 s |
| DiT stage 均值 | 11.108 s | 10.573 s |
| 音视频解码 stage 均值 | 3.898 s | 4.031 s |
| 预热 step3 GPU kernel 数 | 9027 | 7871 |
| 预热 step3 kernel 总时间 | 1452.054 ms | 1408.121 ms |

本轮 DiT 均值减少 4.82%，请求均值减少 2.15%；解码略有波动，不属于本次
融合范围。step3 实际调用 578 次融合核，减少 1156 次 kernel launch。
候选预热请求累计命中 4624 次，gate verified=true、disabled=false。
性能采样未进行逐次对拍，单步 trace 只用于归因，不作为无 profiler 服务耗时。

早期 5 秒、双服务顺序 A/B 的完整音视频 decoded hash 在 baseline 自身
重复请求间已经不同，跨 A/B 逐位输出断言未通过；失败断言及全部产物保留。
该限制不外推到下面独立验证的 10 秒同进程结果。
额外私有审计服务的两次完整生成合计比较 9248 次真实 modulation 调用，
原始 16 位输出存储全部相等；包含 video/audio/text 四种实际 shape。
两次请求均确认 seed=42、seeds=[42]、generator.initial_seed()=42，
重复输出差异的具体来源本轮未定位。审计不计入性能结果。

设备路径另用 CUDA Graph 重复计量以减少 Python launch 间隙，
`[1,8160,4096]` 从 0.2600 到 0.1188 ms，`[1,15810,4096]` 从
0.4936 到 0.2216 ms。该结果不是服务开启 CG 的性能验收。
单调用 event 测量仍显示小 shape 受 Python/Triton launch 开销影响可能更慢，
不能以设备路径倍数推算服务加速。


### 10 秒统一基准

后续采用 BS=1、FP8 W8A16 DiT 与 duration_head 常驻、960×544、10 秒
（241 帧/24fps，成片约 10.04 秒）、Distilled 8 steps、CFG=1、Exact。
text_encoder/connectors/vae/audio_vae/vocoder 采用 component-offload。
本轮仅比较原 eager 表达式与融合 eager，compile 和 CG 均关闭。

同一张 BW1000、同一服务进程中交替切换能力判断，权重及其他路径相同。
两种模式各排除一次含 step3 profiler 的预热，随后各测 3 次热请求。
另跑一次逐次对拍请求，既不计入性能均值，也不参与性能 trace。

| 口径 | 原 eager | HCU 融合 eager |
|---|---:|---:|
| 请求 inference_time 均值 | 32.509 s | 31.830 s |
| DiT stage 均值 | 23.173 s | 22.239 s |
| 音视频解码 stage 均值 | 7.445 s | 7.761 s |
| 预热 step3 GPU kernel 数 | 8979 | 7823 |
| 预热 step3 kernel 总时间 | 3051.507 ms | 2975.236 ms |

本轮 DiT 减少 4.03%，请求减少 2.09%。解码反而增加约 4.23%，
其原因本轮未定位，未把解码变化归因于调制融合。
原 eager 三次请求范围 32.438–32.639 秒，融合 eager 为 31.827–31.834 秒。
单步实际命中 578 次融合核，减少 1156 次 launch。

这一轮 9 个成片（含两次预热、六次性能样本、一次审计）的 decoded 视频
像素 SHA-256 均为同一个值，音频 PCM SHA-256 也均为同一个值，且全部完整
解码出 241 帧。审计请求的 4624 次实际 modulation 调用原始 16 位输出存储
全部相等，覆盖 video `[1,15810,4096]`、audio `[1,251,2048]` 和两种
1024-token text shape。每次请求 seed/seeds/generator.initial_seed 均确认为42。
逐位结论限定于这套配置、同一进程的本轮样本，不据此承诺跨进程或其他规格。

当时的 6 项专项单测通过，覆盖调制数值和回退。
