# GLM-5.4 FP8 FlashMLA decode and HIP Graph replay

Use vLLM 0.33, DTK 26.10, eight gfx938 devices and matching adapter and plugin versions. Use the bundled 08 static placement when starting the TP8 + EP8 weight preload. With a matching healthy preload, reuse the eight IPC workers on port 8053. The examples disable checkpoint reload on IPC failure.

For the optimized offline DP8 + EP8 benchmark, see [aligned HIP Graph replay](graph/aligned/README.md). It accepts physical batches from 8 to 128 in steps of 8 and includes a separate fixed BS64 profile.

## Build

Upgrade the companion hcu-vllm-das-plugin **before** upgrading the Adapter.
The 0.33.0 version string alone does not identify a compatible wheel. Fast
Decode requires Decode ABI 1 and the packaged gfx938 library. Install a verified
platform wheel or run the following from the plugin repository with DTK 26.10.
Paged MTP3 also needs the `load_kernel` interface and `hs_exact` library from
[Plugin #850](https://github.com/HYGON-AI/vllm-plugin-das/pull/850). Older
ABI 1 wheels can lack both.

```sh
python3 -m pip install --no-build-isolation --no-deps -e ./adapter_extension
```

To check a release pair in Adapter CPU CI, run the workflow with
`glm54_plugin_ref` set to the companion plugin revision. This tests both
current and legacy wheels on CPU. The gfx938 release job separately checks
the compiled library in an isolated environment.

After installing the Adapter, check the ABI, dynamic loader and symbols.

```sh
python3 -c 'from hcu_adapter.features.glm54.runtime import decode_library; print(decode_library())'
export MODEL=/path/to/GLM-5.4-Channel-INT4-w4a8
```

Use the same user, temporary directory and MODEL for preload, serving and replay.
By default vLLM manages a private per-user socket directory and uses zero-copy
loading. For an existing custom preload, export the same absolute
`GLM54_IPC_DIR` in all launcher shells (owner-only 0700, no symlink).
The `glm54_ipc` loader uses that directory when no explicit socket is supplied.
The legacy `ipc_cache` loader needs the matching `socket_dir` in its loader
JSON. Keep `fallback` false.
A preload in a different directory or with a different layout cannot be reused.

Set the same MODEL in the preload shell. Run `bash preload.sh` only when the matching preload is absent and all eight devices are available. This selects the packaged 08 placement for both profiles.

## DP8EP8 online Decode

Install the matching gfx938 Plugin and Adapter. With the 08 preload ready,
set `MODEL` to the same checkpoint path and run the following command.

```bash
vllm serve "$MODEL" \
  --served-model-name glm54 \
  --api-server-count 1 \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --max-model-len 148480 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 512 \
  --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.8 \
  --load-format glm54_ipc
```

The service uses port 8000. It maps target weights by IPC and reads just the
prediction layer (78) from the same checkpoint. This DP8 configuration enables
standard MTP3 verification with paged FP8 KV, prefix caching, fused RMSNorm,
paired index transforms and shared expert overlap. It captures 4, 8, 16, 32 and
64 query rows per rank. Each request can contribute up to four rows. The
16-sequence limit is a scheduling ceiling. Available KV pages limit actual
concurrency for long histories.

Check the eight IPC identities and the `GLM54 paged MTP3` messages. Repeating
a 513-token prompt with the same fresh cache salt on the same rank should
report 0 then 512 cached tokens. The explicit DecodeBench connector uses
separate history and kernel layouts and is never selected for ordinary traffic.

Run this service independently of PCP. The two services pack KV with different
row strides and keep DSA keys outside the registered blocks. GLM54 rejects
generic KV transfer and offloading. The dedicated `Glm54DecodeBenchConnector`
only initializes zero history for benchmarks.

## Legacy TP8 online FlashMLA

Run `bash serve_fp8.sh` in this example directory. The vLLM entry uses `--additional-config '{"glm54_decode":{"profile":"fp8_flashmla"}}'`. The profile loads the plugin's packaged library and enforces IPC-only weights, including when launched directly. This default profile requires no extra build.

The equivalent single-node invocation below uses the native IPC directory.
Check the preload health first. Keep the communication settings until verified
on your hardware. Set CPU threads, offline mode and Triton caching as needed.

```bash
export NCCL_IB_DISABLE=1 ROCSHMEM_BACKEND=ipc ROCSHMEM_GDR_DISABLE_HDP=1
export HIP_GRAPH_ACCUMULATE_DISPATCH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
curl -fsS http://127.0.0.1:8053/health
vllm serve "$MODEL" --served-model-name glm54 --host 127.0.0.1 --port 8054 \
  --tensor-parallel-size 8 --enable-expert-parallel --distributed-executor-backend mp \
  --dtype bfloat16 --enforce-eager --max-model-len 2048 --max-num-seqs 16 \
  --max-num-batched-tokens 256 --enable-chunked-prefill --no-enable-prefix-caching \
  --disable-custom-all-reduce --kv-cache-memory-bytes 8589934592 --gpu-memory-utilization 0.80 \
  --load-format ipc_cache --model-loader-extra-config '{"fallback":false}' \
  --additional-config '{"glm54_decode":{"profile":"fp8_flashmla"}}'
```

The profile enables native FP8 KV with unit scale, FlashMLA and DeepEP LL on eligible decode groups. The scheduler supports 16 live sequences in two DP8 waves, a 256-token step budget, 2,048 positions per sequence and 8 GiB of KV memory per device. Speculation is disabled in this profile.

Run `python3 bench_decode.py` in a different terminal after 8054 is healthy. The client submits 32 requests at concurrency 16, each with 1,024 input IDs and 128 generated tokens. It verifies token counts and reports end-to-end output token/s. `--smoke` uses 16 requests and 8 output tokens. Check logs for eight successful IPC bindings and FlashMLA coverage of both waves with 106 attention calls and 28 sliding windows per rank. The benchmark uses seeded synthetic token IDs. Its score depends on the machine and input.

### Online Decode with CUDAGraph

Install the gfx938 Plugin wheel with Decode ABI 1 and IPC ABI 1 first.
The Plugin build includes all four HIP IPC libraries. No separate kernel
build or editable Adapter checkout is needed. Both the launcher and direct
serving validate the exact 08 map before loading weights. Other mappings,
including 32-slot layouts, are rejected for Graph. Eager keeps its own
layout and library checks.

| Maximum sequences | Additional libraries checked at startup |
|---|---|
| 1–16 | None (RCCL only) |
| 17–32 | ep4.so |
| 33–64 | ep4.so, ep8.so |
| 65–96 | ep4.so, ep8.so, ep12.so |
| 97–128 | ep4.so, ep8.so, ep12.so, ep16.so |

The optional `GLM54_DECODE_VERIFY=1` compares projections with the reference
and checks FlashMLA outputs for finite values during each Decode bucket's
warm-up. These checks run outside capture and replay. On vLLM 0.33 graph
cleanup, workers reset captures and close peer mappings before freeing local
buffers. All ranks must participate in normal worker shutdown.

Use `bash serve_fp8.sh --cudagraph`. In the direct command above, keep
`--enforce-eager` for the outer vLLM runner and replace the corresponding
options with the following values.

```bash
--max-num-seqs 128 --max-num-batched-tokens 8320 --no-enable-chunked-prefill \
--kv-cache-memory-bytes 11274289152 \
--additional-config '{"glm54_decode":{"profile":"fp8_flashmla","cudagraph":true}}'
```

The adapter captures the 106-slot Decode forward in a HIP Graph. It chooses
the smallest of 8, 16, 32, 64, 96 and 128 slots that fits the scheduled rows.
Each graph warms up on first use. Every replay refreshes positions, inputs,
the active rows per rank and physical KV addresses. Check the eight workers
for advancing `GLM54 online CUDAGraph replay=` counters. At full concurrency
expect `live=128 width=16`. Leave DeepEP LL off for this profile.

The graph keeps FP8 Q scales separate for each request and stages new KV
locally until one AllGather at the end of the step. For widths 8, 12 and 16,
four streams issue the independent MLA calls and rejoin before the output
projection. For four or more rows per rank the graph uses a tiled BF16
Q projection and HIP IPC for expert dispatch and returns. The 16-row bucket splits V
projection and router scores into two eight-row blocks to preserve the
small-batch results. Every rank receives the
writes before the scheduler can migrate requests. The compact 640-byte
allocation reserves private padding outside the scheduler's KV slots. This
profile needs the 2,048-token context cap and the static 08 IPC layout. At
10.5 GiB per card, total KV capacity can limit concurrency before the 128
sequence cap for longer inputs. Check the startup message for actual capacity.

The 8,320-token scheduler budget fits eight 1,024-token inputs plus active
Decode rows. A separate HIP Graph handles groups of three to eight adjacent,
complete 1,024-token prompts. Each rank attends to one request. Inactive ranks
repeat the last input but skip all KV writes. The graph exchanges FP8 KV,
packs Top-8 expert routes into aligned HIPC segments and preserves the
original CP8 reduction order. Look for `GLM54 prompt wave live=` in the logs.
The first use includes graph warm-up and capture.

Other prompt sizes, partial inputs and smaller groups continue through CP8.
Before the first prompt wave, CP8 can capture one recurring whole-prompt
shape from 512 to 2,048. The first wave retires that graph to bound memory.
Subsequent CP8 inputs run eagerly. CP projections with 6,144 output columns
pad to 16, 128 or 256 rows to bound the number of resident hipBLASLt plans.
Padding is removed before returning to the layer. Scheduling, embedding,
logits and sampling stay in vLLM. The default launcher without
`--cudagraph` retains its existing settings. Run `python3 test_online_graph.py`
for CPU checks.

## Offline HIP Graph

Stop the HTTP consumer and check that 8053 remains healthy. From the same environment, run:

```sh
bash run_graph.sh "$PWD/graph-results" 8 16 32 64
python3 graph/audit_graph.py "$PWD/graph-results" 8 16 32 64
```

Choose a new output directory for each run. The script runs the operator checks first and uses RCCL for Graph replay. It allocates independent 147,456-position zero histories with FP8 USERPTR Host KV and runs two rounds of 1,024 generated tokens per request. The host must support USERPTR and have enough available RAM for the histories plus other processes. At BS64 the histories alone require about 395 GiB. Results include per-rank receipts, output IDs, elapsed times, source and library digests and an offline audit. BS8 also compares ten captured steps against eager execution at offsets 0, 126 and 1022. The zero history is intended for performance measurements.
