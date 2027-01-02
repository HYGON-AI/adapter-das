# vLLM model runner factory seam

The exact Adapter Worker keeps its model-load and mutation hooks. Its upstream `_make_model_runner` override delegates runner selection to `hcu_adapter.bridges.vllm_model_runner`; numerical and model-specific execution stays in a plugin.

Register at extension activation with `register_model_runner_factory(owner, matches=predicate, create=factory)`. The predicate receives the resolved VllmConfig. A selected factory receives `(vllm_config, device)` and returns the runner. With no match, the original bound Worker factory runs unchanged. Multiple matches, conflicting ownership, a selected factory returning None, or registration after selection are rejected. Repeated registration of the identical callbacks is idempotent. Active registrations cannot be inherited through fork; use spawn. An empty registry preserves the official default in a forked process.

The extension retains the returned registration and calls `require_model_runner_factory(registration)` from its health checker. Runner selection freezes the registry. Callbacks are invoked outside the registry lock; they must not install a second worker or bypass the Adapter load lifecycle. A V2 runner subclass can use upstream `pcp_manager_cls` for an explicit out-of-tree PCP implementation. Capability validation, model registration, real attention/cache operations and tests remain the plugin owner’s responsibility.

This adds a startup selection mechanism, not a default model runner or a capability claim for upstream backends. Existing configurations without a matching explicit extension continue through the official runner.

Fork detection runs before acquiring the registry lock. A child rebuilds its lock but refuses inherited active registrations, including forks inside predicates or factories. Each callback is followed by an ownership/process check, including false predicates and successful factory returns.

Idempotent registration with the same owner/callbacks returns the original canonical registration object, both before and after freeze. The returned handle must pass `require_model_runner_factory`; value equality is not a substitute for ownership identity.

The framework-free registry contracts run in `tests/adapter/test_model_runner_factory_cpu.py` under HOSTnone; their filename keeps them outside the vLLM-host-only lane. This verifies registry behavior without pretending to exercise an installed host or GPU.

## Estimate request buffers before loading weights

For the default v0.36 GPU runner, run the following from the Adapter
checkout in the target serving environment. Use the same model, parallelism
and scheduling arguments as the intended service.

```bash
python -m tools.vllm_request_memory "$MODEL" --max-model-len -1
```

The tool uses the installed Core's serve argument parser and engine config.
It reads the model configuration without starting workers or loading weights.
The last line reports bytes per worker for two int32 tables, token history
and multi-dimensional RoPE positions. The initial length precedes KV auto-fit.
For one million tokens (2^20), three position dimensions and 1024 sequences,
these tables total 16 GiB per worker. With 64 sequences they total 1 GiB.
The report separates pinned host memory from device memory.

Sum the pinned portion across workers on each host, including concurrent
services. Compare the device portion with each device's budget. Leave room
for other allocations. To reduce these tables, lower `--max-num-seqs` and
repeat the estimate. Reducing `--max-num-batched-tokens` alone does not
shrink them. Keep Core defaults when the budget allows. Check the actual KV
capacity and graph mode during service validation. Custom model states,
additional draft runners and replacement factories can allocate differently.
