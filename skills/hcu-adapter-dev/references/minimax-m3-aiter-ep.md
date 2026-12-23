# MiniMax-M3：vLLM 0.33 BF16 AITER EP

## 启动前检查

- 区分 `--moe-backend aiter` 与 `--moe-backend triton`。前者调用 `aiter.moe`
  的 raw Triton solution，不是直接选择 Core Triton，也不是 ASM。不要全局打开 ROCm AITER。
- 先确认 Core 的 `AiterUnquantizedExperts` 在构造时查询平台兼容对象的
  `consumes_expert_mask(moe_config)`，且 `RoutedExperts.expert_map` 遵守此决定。
  实测 Core 在 `6d95a597b8` 上另有这个接口补丁。**缺少该接口时不要部署本方案**；
  只安装 Adapter 不能保证拿到正确映射。配套使用 Plugin #591 的 BF16 128-token 页支持。
- 控制进程及 spawn worker 都要识别 `minimax_m3_vl` 和唯一架构
  `MiniMaxM3SparseForConditionalGeneration`。当前模型配置优先于进程缓存。
  使用 BF16、OAI SwiGLU
  (`alpha=1.702, beta=1, limit=7`) 和独立、未填充的专家。把 W13 的两段 gate/up
  转成逐通道交错布局，不能再次做 ASM shuffle。不要把该布局用于其他模型。
- 纯 TP 和 EP 都需要 Adapter Worker 保护 W13 分片导出和更新。建议使用默认 Worker
  和 `--distributed-executor-backend mp`。需要 Ray 时可选 `--moe-backend triton`。

- M3 AITER 不支持 `sparse_nccl` 和 `nccl_m2n` 在线更新。使用完整 checkpoint
  重载。M3 AITER 不支持 Tensorizer 加载或导出；使用 `sharded_state` 保存和
  恢复逻辑布局。

## 路由异常排查

1. EP 必须收到长度 E 的 global-to-local 编号表；E+1 仅移除末尾的 padding sentinel。
   本地编号从 0 开始且每个编号只出现一次，非本地填 `-1`。加载后会检查 Core 实际采用的
   `consumes_expert_mask=False` 和编号表。缺表、重复编号或传入 0/1 mask 时会报错。
   静态映射在 Graph 捕获前完成校验，替换映射后需重新预热。
2. 同一 token 的每个无效 top-k 槽用 `local_experts + lane` 作为独立虚拟 ID，权重归零。
   传给 vendor 的 map 为本地 identity 后接 top-k 个 `-1`。全无效行输入清零。
   不能统一改成专家 0：排序时重复 ID 会覆盖有效路由，零权重也不能消除未写入的值。
3. 跑 `python -m pytest -q tests/adapter/test_m3_aiter_routes.py`。再用真实权重尺寸
   覆盖本地 0、混合非本地、全非本地、padding 和变输入 Graph replay。单卡不证明八卡通信。
4. 八卡服务启动后，先要求 `17 × 23` 正常 stop 且答案为 391，再跑完整 HumanEval。
   保存逐题 finish reason、最终答案和评分；截断无答案仍计入分母，不能只报告成功返回的题。

[实测启动命令、软件组合和逐题异常](../../../docs/validation/minimax-m3-v033/aiter-ep8.md)
