# SGLang residual_gate_add 的 HCU 适配

恢复社区已有 `residual + update * gate` 融合能力，归 adapter。
使用 `hcu_adapter.diffusion_residual_gate.install()`，由 SGLang bridge 自动安装，
无需额外环境配置，不按 gfx 型号限制。不复制 C++ kernel，不修改社区源码。
开发遵循 `skills/hcu-adapter-dev/SKILL.md` 及其 CUDA 算子兼容参考。

## 接入与回退

保留上游 `residual_gate_add`、custom op、schema、fake handler 和输出分配。
仅扩展 HIP 下 BF16/FP16 连续 residual/update 的能力判断，支持 full、共享通道、
每 token、每 batch 通道 gate；后者沿用原小 gate contiguous 处理。
不支持的 dtype/layout/device、空输入及非 HIP 调用保留原路径；
含 NVIDIA PTX 的转置 Triton 分支不在本次启用范围。
compile tracing 保留原表达式，Graph 在预热后使用原 C++ kernel。
forward 不打印日志、不增加主机同步。

## FP16 默认编译约束

HIP 编译器会将 FP16 乘积舍入及残差加法收缩成 `v_pk_fma_f16`，
与两步 eager 的舍入边界不一致。仅此 factory 的 FP16 编译默认追加
`-ffp-contract=off`，原参数保留，BF16/FP32 与其他 JIT factory 不变。
额外参数进入社区 BuildSpec/cache key，旧二进制不会冒充新编译配置。

保留上游 cache_once 函数对象、已有别名和 result_map 对象；只替换其加载闭包。
安装时清除其中旧 FP16 结果，其他 dtype 已缓存模块保留。
通过私有 globals 中的 load_jit 门面补参数，不改全局编译函数。
闭包、签名变化会拒绝安装，不静默猜测接口。

## 验证

专项命令：`python -m pytest tests/adapter/test_diffusion_residual_gate.py tests/kernels/test_residual_gate_add.py -q`。
GPU 用例显式设置 `HCU_ADAPTER_RUN_GPU_TESTS=1`，测试开关不影响生产默认行为。
CPU 协议覆盖旧缓存/别名、FP16 参数及其他 dtype 隔离；GPU 契约覆盖真实公开入口、
广播/尾块/非对齐、特殊存储值、输入不变、变输入 Graph、compile 原路径和回退。
2026-11-27 在 BW1000/gfx936 容器内，本文件两组测试及 modulation 回归合计
18 passed、10 subtests passed；两仓 L0 通过，adapter 留有既有警告。
实际 FP16 默认 JIT 构建文件确认包含 `-ffp-contract=off`，与旧构建使用不同缓存键。

同一服务进程、同一橘猫视频提示词及 seed=42，对比关闭/开启本项适配。
BS=1、FP8 W8A16 DiT 与 duration_head 常驻，其他组件 offload；
960×544、241 帧/24fps、10 秒、Distilled 8 steps、CFG=1、Exact，compile/CG 关闭。
候选逐次审计 3072 次 C++ 更新，1536 次视频 `[1,15810,4096]`、
1536 次音频 `[1,251,2048]`，gate 均为 `[1,1,D]`；原始 BF16 存储全部相等。
两个成片的视频 RGB24 与音频 PCM SHA-256 分别完全相同，均有 241 帧。
本轮候选包含同步逐次对拍，不用于性能结论，不外推到其他硬件或配置。
测试服务结束后清理，原 30052 服务保持运行且未重启。
