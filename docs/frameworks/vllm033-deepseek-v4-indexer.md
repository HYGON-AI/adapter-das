# DeepSeek-V4 Flash C4 indexer candidate

## Final frozen-source qualification (2026-12-12)

Read [the current commands, scores and dependency boundaries](../../skills/hcu-adapter-dev/references/deepseek-v4-flash-int8-qualification.md).
The final nmz105 source-overlay run passed original-command startup, main/MTP
Graph and two actual64-client prefix waves, then scored162/164 (98.780488%)
on complete HumanEval: stop163, max_tokens1 (/145), request errors0. The user
accepted the measured accuracy for submission; the strict all-stop audit
remains failed. The historical combinations below do not qualify a different
installed stack or replace this source-bound result.

The gfx938-only native prefill provider is bound to each layer and passed
through the explicit Core `prefill_logits_provider` invocation seam. It must
not consult a construction-only global config during inference. Preserve the
Core ordered-C4 interval boundary, source-owned FP8 keys, cache/top-k and
Graph ownership. No arbitrary-unordered-interval native qualification or gfx936
provider admission is claimed. The paired native tests retain an independent
signed FP64 reference, output ownership and changing-input Graph checks.

Replacing the prefill scorer alone did not fix the96GiB OOM: the final private
Core also selects reduced C4 decode scratch and accounts for3.79GiB per-shard
persistent allocations retained after Graph profiling. Those changes are not
provided by these public repositories. The final same-source811 run uses its
own gfx936 native path and score, documented below and in the linked report.

The target is genuine gfx938 with the DeepSeek-V4 Flash profile: hidden4096,
64 indexer heads, head dimension128 and top-k512, using TP8/EP and PCP1/DCP1.
The source-overlay serving candidate has passed the scoped model gates below.
This is not a rebuilt installed-stack qualification or old-version equivalence.

The existing Plugin-published `HcuV41SparseAttnIndexer` delegates this additional
profile to Adapter's `features/dsa/deepseek_v4_indexer.py`. With the gfx938
provider ABI it calls `vllm::rocm_aiter_sparse_attn_indexer` directly. On gfx936
or the original v0.33 ABI it uses a private TP binding of the same function,
with a bounded Torch prefill fallback (see the [shared contract](vllm033-c4-shared-admission.md)). Core
retains metadata, profiling reservations, packed-cache gathering, FP8 scoring,
top-k selection and breakable Graph ownership. The original compressor remains
the only K writer. No model, scheduler or indexer loop is copied, and no HCU
architecture is disguised as CDNA. The global AITER toggle stays unchanged.

Core's startup registers this operator only for its admitted architectures.
On the exact HCU profile, Adapter registers the original Core function and fake
implementation through `direct_register_custom_op` if absent, preserving its
mutation schema and dispatch key. Existing registrations are not overwritten;
the global AITER registration flag and unrelated operations are not changed.

Only ratio4, FP8 source-owned K with `ue8m0` scales and quantization block128
are admitted. FP4, candidate buffers, PCP/DCP and other topologies are refused.
Other models retain their existing branches. The existing
`HCU_DISABLE_OPS=vllm_sparse_indexer` switch disables this additional admission;
disabling it after construction refuses calls rather than silently switching
implementations. Start a fresh process after changing the switch.

`tests/adapter/test_deepseek_v4_indexer.py` checks profile exclusions and exact
argument/buffer ownership with CPU tensors and an intercepted native call.
`test_hy4_sparse_indexer.py` checks dispatch through the actual shared base.
Neither test claims native numerical execution.

For an isolated device diagnostic, extend the existing probe with:

```bash
HIP_VISIBLE_DEVICES=7 CUDA_VISIBLE_DEVICES=7 HCU_ADAPTER_HOST=none \
VLLM_PLUGINS=hcu_adapter VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
.venv/bin/python tests/tools/_probe_vllm_sparse_indexer.py \
  --deepseek-v4-gfx938 --model /path/to/DeepSeek-V4-Flash-Channel-INT8-w8a8 \
  --mtp 3 --graph --output /path/to/new-evidence
```

Run only on a verified idle card, with this Adapter/Plugin/Core selected.
The probe loads actual checkpoint configuration, constructs official metadata,
checks eager and changing-input Graph selections against its independent CPU
reference, and preserves failures. Its bounded component configuration is not
the full model's serving contract. Ragged/padded decode and aligned/packed cache
views require separate probe runs. Keep the original full-context service and
complete isolated HumanEval164 as independent acceptance gates, with the Core
registered-scale loading fix and Plugin's clamped INT8 experts in the same
runtime. Do not report a model score before those gates run.

On 2026-12-11, the source-overlay native MTP3/Graph probe passed on gfx938,
including three changed-input states with unchanged caches and stable pointers.
The padded/unequal-MTP profile also passed; the actual metadata builder flattened
these requests and reported `requires_padding=False`, so this is not evidence
for Core's separate padded-weight path. CPU admission/registration/dispatch
regressions passed 40 tests. Installed-wheel and full-model gates remain separate.

The candidate pure-Python Adapter wheel also passed all 40 contracts from an
isolated installation, with every RECORD entry and source-owned payload checked.
It is a `0.0.1+hcu.dev0` development artifact, not a release or a native rebuild.
The paired Core/Plugin remained source overlays in that CPU-only check; installed
startup, device execution and model accuracy are not established by this result.

Calling the registered Core indexer does not establish selection of an optimized
AITER scorer. On gfx938 the original-command prefill used Core's PyTorch FP8 MQA
fallback. A separate 64-client long-prefix gate exhausted memory in its full
heads-by-queries-by-keys score intermediate (15.67 GiB allocation). The paired
Core query-tiling candidate preserves the scorer math and scheduling limits;
its CPU footprint/numerical gate and the subsequent real-device/Graph component
gate passed (16 CPU, 16 GPU eager, 16 GPU Graph cases). Original-command
service/concurrency and model revalidation remain pending. Do not replace this dependency by globally enabling
AITER or by borrowing the V4.1 SHUFFLE decode path for C4 storage.

The earlier full isolated HumanEval run reported 162/164; HumanEval/145 hit the
unchanged 30000-token limit, so the strict all-stop acceptance gate failed.
That pre-tiling score does not qualify the new Core candidate or establish
old-runtime equivalence. Preserve both the score and the failed strict audit.

After the paired Core workspace fix, the unchanged original serving command
completed two shared-prefix waves of 64 clients on 2026-12-11. Both waves
reached 64 running requests; all 128 responses completed normally, with prefix
hit deltas of 129024 and 131072 tokens. The original workspace OOM did not recur
in these waves. The subsequent full isolated HumanEval run passed 163/164
(pass@1 99.390244%); all 164 requests stopped normally without truncation or
request errors. HumanEval/145 failed its code test. These results supersede
neither the preserved earlier failures nor the unperformed old-version,
near-maximum-context and rebuilt installed-stack gates. The tested runtime used
source Python over the recorded installed v0.33 native binaries.
# BW1000 gfx936 candidate

The exact DeepSeek-V4 Flash C4 path now admits genuine gfx936 as well as
gfx938 without changing compression, FP8 storage, TP8/EP or Core operator
ownership. The generic probe accepts `--deepseek-v4 --expected-arch gfx936`;
the historical `--deepseek-v4-gfx938` remains an alias with a gfx938 default.
CPU admission is not device qualification. On 2026-12-12 the gfx936 run used
the final frozen nmz Python sources with paired gfx936 native libraries, not
gfx938 binaries. MQA eager/Graph (48 cases), INT8 linear (96 cases), C4
padding/aligned/packed Graph and expert changing-input Graph gates passed.
The original 811 recipe, main/MTP Graph and two actual 64-client prefix waves
passed (128/128 responses, peak64 each, prefix hits129024/131072).
Complete HumanEval scored161/164 (98.170732%), with162 normal stops, two
30000-token truncations (/132 and /145), and zero request errors. /32 also
failed its generated-code test. Scoring exited0; strict all-stop audit exited1.
The user accepted this measured accuracy for submission; the audit remains
failed. This is source-overlay qualification with paired private Core/native
dependencies, not rebuilt-and-installed wheel or 65536-token boundary coverage.
