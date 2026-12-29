# vLLM 0.33 all-to-all provider registration

Adapter owns platform admission and dotted provider registration; Plugin owns
the actual transport manager and optional communicator implementations.

`hcu_adapter.bridges.vllm_all2all` registers manager/communicator class paths.
The same owner may register idempotently; foreign replacements are rejected.
`HcuPlatform.get_device_communicator_cls` uses the existing official platform
query. Unknown/unregistered backends retain the original platform communicator.
Do not add Core platform methods or replace Core's `CudaCommunicator` globally.

The paired DeepSeek-V4 Channel-FP8 Plugin selects its own communicator for
`deepep_auto`; this registration bridge alone neither enables the model nor
qualifies DeepEP execution. HT/LL kernels, shared-buffer cleanup, graph capture
intent and token-scale layout remain Plugin responsibilities.

Regression entry: `tests/adapter/test_all2all_registry_cpu.py`. These tests
exercise registration, owner refusal and class-path contracts without HCU
execution. Model service/accuracy evidence belongs to the complete paired port;
never substitute a passing registry test for those gates.

The submission-time intermediate Adapter/Plugin trees pass 37 combined CPU
tests from this registry suite and `test_deepep_auto.py`, with all GPUs hidden.
This checks that the first feature commits do not depend on the later model
registration or C4 feature files.

The delivery uses Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d`, Adapter base
`d83d04a7acae9f640575aa5546894620dc2366f8`, and Plugin base
`9ff7c4f6b2140e0c97cec7c578aec6b849afd9c8`. Core remains unmodified.

Rollback requires reverting the paired Plugin registration before removing
this bridge and starting a fresh process; do not mutate a live communicator.
