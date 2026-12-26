# GLM-5.4 FP8 FlashMLA decode and HIP Graph replay

Use vLLM 0.33, DTK 26.10, eight gfx938 devices and matching adapter and plugin versions. Use the bundled 08 static placement when starting the TP8 + EP8 weight preload. With a matching healthy preload, reuse the eight IPC workers on port 8053. The examples disable checkpoint reload on IPC failure.

For the optimized offline DP8 + EP8 benchmark, see [aligned HIP Graph replay](graph/aligned/README.md). It accepts physical batches from 8 to 128 in steps of 8 and includes a separate fixed BS64 profile.

## Build

Install the companion plugin from a gfx938 wheel or install its `adapter_extension` in editable mode with DTK 26.10. Installation builds the FP8 Decode library when hipcc supports gfx938. Confirm the installed path and set the checkpoint directory.

```sh
python3 -c 'from hcu_vllm_das.parallel.glm54_decode import library_path; print(library_path())'
export MODEL=/path/to/GLM-5.4-Channel-INT4-w4a8
```

Set the same MODEL in the preload shell. Run `bash preload.sh --static` only when the matching preload is absent and all eight devices are available. This selects the packaged 08 placement for both profiles.

## Online FlashMLA

Run `bash serve_fp8.sh` in this example directory. The vLLM entry uses `--additional-config '{"glm54_decode":{"profile":"fp8_flashmla"}}'`. The profile loads the plugin's packaged library and enforces IPC-only weights, including when launched directly. No extra kernel build or library path is needed for online Decode.

The profile enables native FP8 KV with unit scale, FlashMLA and DeepEP LL on eligible decode groups. The scheduler supports 16 live sequences in two DP8 waves, a 256-token step budget, 2,048 positions per sequence and 8 GiB of KV memory per device. Speculation is disabled in this profile.

Run `python3 bench_decode.py` in a different terminal after 8054 is healthy. The client submits 32 requests at concurrency 16, each with 1,024 input IDs and 128 generated tokens. It verifies token counts and reports end-to-end output token/s. `--smoke` uses 16 requests and 8 output tokens. Check logs for eight successful IPC bindings and FlashMLA coverage of both waves with 106 attention calls and 28 sliding windows per rank. The benchmark uses seeded synthetic token IDs. Its score depends on the machine and input.

## Offline HIP Graph

Stop the HTTP consumer and check that 8053 remains healthy. From the same environment, run:

```sh
bash run_graph.sh "$PWD/graph-results" 8 16 32 64
python3 graph/audit_graph.py "$PWD/graph-results" 8 16 32 64
```

Choose a new output directory for each run. The script runs the operator checks first and uses RCCL for Graph replay. It allocates independent 147,456-position zero histories with FP8 USERPTR Host KV and runs two rounds of 1,024 generated tokens per request. The host must support USERPTR and have enough available RAM for the histories plus other processes. At BS64 the histories alone require about 395 GiB. Results include per-rank receipts, output IDs, elapsed times, source and library digests and an offline audit. BS8 also compares ten captured steps against eager execution at offsets 0, 126 and 1022. The zero history is intended for performance measurements.
