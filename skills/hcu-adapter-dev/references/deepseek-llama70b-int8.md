# gfx938 dense INT8 port from the audited upstream Adapter

The original gaoffang fork at 603274d predates the generic dense INT8 hipBLASLt
provider. The initial model port carried only the two provider files, their
scaled-MM integration/admission and contract/native regressions from Adapter
b9c0a9f, rather than the other 209 upstream commits. Relevant lineage starts at
5f56a78, includes c9e9277 and the
handle/stream/Graph lifetime fixes through 8813c8a. This is a selective port of
existing code, not a new tuning result or an independently measured speedup.

The provider accepts dense contiguous INT8 A[M,K]/W[N,K], FP32 token/channel
scales and BF16 output on actual gfx938. It uses the installed hipBLASLt ABI,
source/header/vendor-library content-addressed build cache and independent
offline plans. Serving does not time algorithms. Cold capture, unavailable
heuristics, exhausted resources and unsupported epilogues retain official
Triton, never the legacy channelwise dispatch that can leave output unwritten.
Do not restore shape blacklists or weaken integer reference comparisons.

Capture handles remain graph/stream-owned; eager work uses completed handles,
and retirement/reuse does not invoke HIP in user-object callbacks. Preserve
auxiliary-stream capture, changed-input replay, concurrent graph ownership,
resource exhaustion and fault-injection regressions. The native test suite
uses CPU integer matmul plus exact BF16 conversion as its independent reference.
The existing fresh-process `HCU_DISABLE_OPS=vllm_scaled_mm` or
`ops.vllm_scaled_mm: triton` restores the official execution bridge.

This model remains TP2, BF16 compute, dynamic token INT8 activations,
per-channel INT8 weights and FP8 E4M3 KV. Neither W4A8/MoE nor a different
FP8 weight format is implied. The required original serving/full HumanEval
gates and deployment limitations are recorded with the Plugin model recipe;
native component success alone does not qualify model accuracy.

## Verified clean-Core run — 2026-12-10

Core `3e7a4fe40edcd2d4a3a19641c27413612dd3cb0d` remains clean. nmz30/BW1100
actual gfx938, TP2 on two physical GPUs only; original launch parameters remain
unchanged. Target Transformers 5.20.2 / tokenizers 0.23.3 are not upgraded.
The final branch combines the scoped mirror aliases and graph-safe dense INT8
port with the paired Plugin; acceptance belongs to this integrated combination.

Fresh HumanEval pass@1: **151/164 (92.0731707317%)**, exit 0, 164 unique
predictions and finalized reviews, matching the preserved 0.28 baseline
**151/164 (92.0731707317%)**. No aggregate decline or claimed improvement;
there are four per-task regressions and four improvements. Target has 10
max_tokens truncations versus baseline 11. Two regressions are truncations,
one is generated Python syntax and one a nonterminating generated algorithm
caught by the unchanged four-second scorer. Do not edit predictions or relax
that timeout. Generation remains seed 42, batch 8, temperature 0, top_p 1,
max_tokens 30000, request timeout 6000 seconds. Benchmark input SHA256:
`037b7319646c84bda46d7572427cb18500acd48697976951fdd044acf63a9034`.

Original service/HTTP tokenizer, prefix hit delta 1536, actual 64-way running,
finite logprobs and 131072-token boundary all pass. Native INT8: 32 passed;
E4M3 model-geometry suite: 101 passed; Plugin portable: 202 passed. No native
component result is substituted for the full 164-task evaluation. Four optional
startup environment-summary diagnostics fail identically on untouched fork base
603274d; they remain documented rather than counted as passing.

Evidence: project `run/clean-core-20261210_101600`, including raw predictions,
reviews, commands, protocol checks and source/native hashes. This is source
Python overlay plus installed native qualification, not a complete rebuilt-wheel
model qualification or a speedup claim. The payload-only Adapter wheel test
passes for both native sources. Historical modified-Core 152/164 is not this
run's score. See the external final delivery receipt for the committed heads.

## PR319 main refresh — 2026-12-10

The existing model PR is refreshed by merging upstream main at
`f875bed7fe8cee5a7f247473b2a6874844e586b7`, without rewriting feature commits.
Preserve both catalog additions, upstream CuteDSL/Sleep guidance and the
upstream FP8/INT8 wheel-payload regression; regenerate the tier matrix from
the merged catalog. The original INT8 provider files already match this main
and must not overwrite newer upstream owners. The tokenizer integration test
is classified with its pinned dedicated CPU job rather than silently omitted
from the manifest or added to the minimal dependency suite.
Select the dense INT8 contracts through the main CPU manifest rather than
retaining the initial port's duplicate hand-written workflow step. The two
metadata/binding-only `test_vllm_scaled_mm_*` suites join the existing offline
CPU allowlist, while loaded SGLang processes retain the vLLM-host isolation
guard. Require actual CPU execution rather than counting host-scoped skips.

The full-model results above belong to the original qualified source heads.
CPU conflict-resolution checks do not qualify this refreshed main combination
as a second service/HumanEval run. Keep the merge regression evidence separate
from the original source/native manifests.
