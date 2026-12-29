# MiniMax-M3 的 SM90 通信融合准入

用途与范围：SGLang 1.0.0 MiniMax-M3 在 HCU 的 CUDA 平台语义下，可能将真实
gfx938 的 capability 数字解释成 NVIDIA SM90 cluster-launch 能力。模型构造、
terminal finalize 和加载后预编译都使用 `_uses_push_plane_fusion`；只关闭
custom all-reduce 的启动参数不能阻止加载后请求 symmetric workspace，进而误入 NVML。

`hcu_adapter/bridges/sglang_minimax_push_plane.py` 在真实 HIP 上识别已核对的
官方零参数探针，将其结果设为 False。通过现有 post-import 入口安装，保留函数
对象和已缓存别名；登记成功后才发布。CUDA 构建、缺失接口及未知来源函数保持
原实现。不改官方源码、全局 CUDA 语义或 GPU capability，不引入新环境变量。

开发与检查使用 `skills/hcu-adapter-dev/SKILL.md`：输入应包含官方探针来源、
真实硬件、失败调用链和实际启动配置，交付包括兼容守卫、离线回归及真实入口验证。

2026-12-28 在 adapter `0a9e6e1` 上加入此兼容变更。修改范围为该桥、
`infra/platform_seam.py` 的安装注册、CPU 测试清单及
`tests/adapter/test_sglang_minimax_push_plane.py`。以 HOSTnone、隐藏 GPU 的
进程运行新测试、`test_platform_env.py` 和 `test_platform_seam_ar_hw_truth.py`，
新回归 7 项、已有平台回归 6 项均通过。覆盖原故障复现、缓存 callable、幂等、
CUDA 保留、未知接口保留、登记失败、已导入模块的安装、普通 import 前挂钩与
全新解释器回归。离线子进程显式选用 HOSTnone 并隐藏 GPU，防止父进程的
SGLang bootstrap 在测试断言前触发设备初始化或超时；导入钩子夹具临时隔离
已有 finder，并在退出时恢复。

12:16 在 nmz46 的 SGLang 1.0.0 服务容器中，通过真实 bootstrap/import 后调用
文本及多模态类的 `precompile_kernels_after_loading`，两者均返回且未进入
NVML 路径。官方 MiniMax 源文件执行前后 SHA256 一致，进程退出码为 0；
此探针未加载模型权重。

真实宿主验证与完整服务重启记录保存在部署运行目录。离线准入回归不代表完整
模型启动、生成精度或 HumanEval 已通过；本配方关闭 prefill/decode CUDA Graph，
不据此声明 Graph 验收。
