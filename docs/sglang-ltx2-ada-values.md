# LTX2 Ada values 的 HCU bitexact 核对

2026-11-27，在 BW1000/gfx936、PyTorch 2.11.0 / HIP 7.2 容器内，
上游 `ltx2_ada_values9` 原实现通过算子级 bitexact 核对。
社区基线为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。
它可以直接在 HCU 执行，本项仅补测试及验证记录，无需新增 adapter 实现或 plugin hook。

## 计算与布局

源码：`sglang/kernels/ops/diffusion/modulate/ltx2_ada_values_triton.py`。
消费者：`sglang/multimodal_gen/runtime/models/dits/ltx_2.py` 的
`_ltx2_try_fused_ada_values9` 与 `LTX2TransformerBlock.forward`。

输入为 BF16 timestep `[B,S,9*D]` 以及 BF16/FP32 table `[9,D]`。
第 i 组输出等于 `table[i].to(bfloat16) + timestep.reshape(B,S,9,D)[:,:,i,:]`，
加法结果保存为 BF16。必须先对 table 做 BF16 舍入；先 FP32 相加再一次转换
不符合原模型语义。本算子没有归约、GEMM 或乘加收缩。

九组参数分别供 self-attention、MLP、文本 cross-attention 使用，
每组三个值按 shift、scale、gate 顺序排列。
原方法按三组 slice 分别分配加法结果，再返回 unbind view；
融合实现分配一块 `[9,B,S,D]` 存储，返回九个互不重叠的连续 view。
两者在 B/S 大于 1 时 stride 可以不同，数值与消费者的广播语义保持一致；
不能用 stride 完全相等作为验收条件，也不能假设九个返回值来自九个独立 allocation。

## 验证范围

测试：`tests/kernels/test_ltx2_ada_values.py`。
参考直接调用上游 `LTX2TransformerBlock.get_ada_values`，使用原来的
`slice(0,3)`、`slice(3,6)`、`slice(6,9)`，未改社区源码。

容器内执行，显式设置 `HCU_ADAPTER_RUN_GPU_TESTS=1`：

```bash
python -m pytest tests/kernels/test_ltx2_ada_values.py -q
```

结果：**27 passed**，另有一条既有 pytest import-rewrite warning。

- BF16/FP32 table，连续及有间隔的行 stride、非零 storage offset。
- D=256/768/2048/4096/8192，B/S 包含 `(1,1)`、`(2,3)`、`(2,17)`。
- 全部 65,536 种 BF16 输入存储位型及零、次正规数、无穷、NaN、抵消、溢出。
- FP32 table 的 BF16 舍入中点及相邻值；负控确认舍入发生在加法前。
- 输出顺序、连续性、共享存储的独立区间，输入不修改。
- D=2048/4096 的同地址变输入 Graph replay，同时改变 table 与 timestep。
- `torch.compile(fullgraph=True)` 的两轮变输入结果与原 eager 表达式逐位一致。
- 模型实际 helper 命中上游公开入口；TP、dtype、shape、device、stride 不支持时拒绝融合。
- kernel 异常沿用上游返回 None 并锁存 runtime-disabled 的行为。

非 NaN 输出比较原始 16 位存储，包含正负零；NaN 只比较位置，不保证 payload。
没有扩展上游支持范围，也没有新增首次验证 gate、forward 日志或同步。

本轮按要求只验收算子，整视频 A/B 留待多个算子合并验证。
临时整跑服务在就绪前取消，没有提交生成请求；原 30052 服务未重启。
本轮未做性能测量，不据此宣称端到端加速。
