# Aligned DP8 offline Decode

This example runs GLM-5.4 W4A8 with eight gfx938 devices, vLLM 0.33, DTK 26.10 and the companion GLM-5.4 plugin. It reuses the existing 08 static placement and the IPC-only weight loader. It does not start a server, load checkpoint weights on a cache miss, or change the serving scheduler.

## Running a check

Run these commands from `examples/glm5.4-w4a8`. Use a matching healthy preload and leave the HTTP consumer stopped. See the [build and preload instructions](../../DECODE.md). The environment needs the plugin's FP8 Decode and C4 libraries, DeepGEMM with HIP IPC support, LightOp, FlashMLA, Triton and `aicc`. FP8 Decode uses the installed plugin library. Run `bash build_kernels.sh` once for C4 under this example’s `lib` directory. Use absolute paths for `MODEL` and any overrides of `GLM54_C4_LIB` and `GLM54_STATIC_MAP`.

```bash
python3 -B graph/aligned/test_aligned.py
HIP_VISIBLE_DEVICES=-1 TRITON_INTERPRET=1 python3 -B graph/aligned/cpu_check.py

export MODEL=/path/to/GLM-5.4-Channel-INT4-w4a8
python3 -B graph/aligned/dispatch.py ./check-results sweep check
```

Replay requires physical devices 0–7 in preload order. An explicit HIP, ROCR or CUDA visibility list must match `0,1,2,3,4,5,6,7`. Hidden, partial and reordered lists fail before worker startup. All workers check NUMA affinity before registration and confirm restoration and diagnostic output before proceeding. Run `python3 -B graph/aligned/test_numa.py` in the Linux image to check both paths with CPU Gloo.

Run `python3 -B test_replay_validation.py` in the image to inject incorrect greedy IDs and a one-rank output error on CPU. Both Gloo ranks must report the write failure and complete the next collective.

Use a new output directory for each invocation. The launcher validates the entire list before creating it. The physical global batch must be a multiple of eight in [8, 128]. `sweep check` covers all 15 non-frozen sizes. **Explicitly requesting 64 always runs the fixed 1,024-step profile**, including in a mixed list. The fixed worker uses pinned projection plans and features and checks all eight output digests against the archived reference. It does not run a search.

| Mode for other sizes | Independent zero history per request | Reference comparison |
| --- | ---: | --- |
| check | 4,096 | Four steps of full logits and four graph steps of greedy output |
| long | 147,456 | Four steps of logits and the first 32 of 1,024 graph steps |
| full | 147,456 | Four steps of logits and all 1,024 graph steps |

```bash
python3 -B graph/aligned/dispatch.py ./full-results 8,16,32,64,96,128 full
```

For dynamic batches the reference gathers all vocabulary shards and applies argmax. Only the optimized graph uses sharded greedy reduction. Each receipt lists `reference_features` and `features`. Ranks vote after saving tokens, outside the timed window. A failed write invalidates the run even if some rank files exist. The fixed BS64 path still checks its pinned digest.

Large histories are expensive. Each request needs 78 independent 576-byte KV rows per history position in mapped host memory. At BS128 this is about 790 GiB. The launcher reserves another 160 GiB of available host memory and checks minimum free device memory across ranks. Long runs above BS96 use separate processes per width and FP32 RCCL returns. Smaller buckets use sparse HIP IPC returns in the optimized path. All workers keep FP32 routing weights and return accumulation and BF16 index keys. The benchmark uses greedy decoding without speculation.

The output contains the run plan, source hashes, per-process logs and exit codes. Dynamic workers write eight rank records to `m<width>/receipt.json`, plus per-rank token files for timed runs. The fixed group writes `fixed/receipt.json` and per-rank token files. Throughput counts committed global output tokens divided by the longest rank wall time. Compilation, capture and warm-up are excluded. Zero-filled history exercises addressing, bandwidth and compute. It cannot establish real-prompt answer quality.

## Partial final batches

Dataset length is unrestricted. `buckets.evaluation_batches(total, batch)` returns stable dataset indices with trailing `None` slots. Use the physical width for execution and pass only the live prefix to the row mask. For 164 records with a limit of 128 the two physical batches are 128 and 40, with 36 live rows in the second. Call `part.answers(rows)` with one row per slot to keep only genuine results. This helper handles indexing. The synthetic replay itself does not read a dataset or grade answers.

The graph keeps row ownership fixed. Active counts can only shrink until reset. Padding cannot write new KV rows or dispatch live experts, and padded outputs have ID -1. The checks include fully inactive ranks, shrinking to one live row, restarting the same graph, and 36 live rows in the 40-slot graph. The separate BS64 benchmark always runs a full batch.
