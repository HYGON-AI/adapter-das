# GLM-5.4 W4A8 PCP8+EP8 C4R4 replay

Use the [PCP setup](PCP.md), its static HIPC preload, the matching plugin checkout and vLLM 0.33 on gfx938. `serve_pcp.sh` selects C4 by default and resolves the optimized DeepEP schedule automatically. Run these commands in separate terminals from the same bind-mounted workspace. Choose a fresh RUN for each attempt. Verify that the only existing card users are the eight matching producers and the loopback API port 8054 is free.

Inside the shared workspace mounted in the container, set MODEL to the checkpoint. Keep the matching owner on port 8053 alive.

## Communication candidate 08

The example below uses the 08 placement in [pcp_c4_08.json](pcp_c4_08.json). Its SHA-256 is `0af5bebc99053a1b83e987d143707a567f1f92cc1cef784a70cc9b62a971adf9`. This map was fitted to estimated per-expert counts from a previous 2048-row C4R4 suffix. It is workload-specific. The producer and consumer both bind the layout digest. `preload.sh --static` and the default `serve_pcp.sh` configuration use the 08 placement packaged with the adapter. Set `GLM54_STATIC_MAP` on both sides to use a different placement. Set PLACEMENT to the matching file relative to the host workspace for qualification.

Use `python3 check_preload.py --layout 08 --require-08-map PRODUCER_LOG SERVICE_LOG` from this directory for qualification. The eight consumers must match the producer and report the 08 mapping digest or all eight `auto_08` decisions. The default checker expects ordinary TP8 weights. With `--layout 08` alone, legacy logs without mapping evidence can still verify the 33-slot storage size and rank identities. Their `placement_08` result is `unverified`. A conflicting mapping fails either check.

For custom 256-slot maps, use the companion Plugin with bounded EP8 dispatch. The masked path sends at most 256 rows per rank per round. Each expert can receive at most 2048 tokens. The four padded expert buffers together use at most 1.75 GiB per round. Other allocations and communication buffers are additional. Completion logs show `ep=masked:1` for that path and `ep=contiguous:128` for aligned DeepEP. The static layer checker supports both 32 and 33 slots per rank.

Only full 16384-token suffixes at position 131072 with a shared physical prefix use the remapped attention path. Other requests use regular PCP attention.

The matching 08 layout, local gfx938 EP8 group and HIP route symbol enable the optimized DeepEP schedule by default. The worker reports `GLM54_C4 EP policy ... reason=auto_08`. See the matrix section for the companion Plugin wave sizes. Indexed AllGather starts early and Radix Top-2048 is selected by default when its symbol is available.

For a comparison, use `GLM54_C4_EP_SCHEDULE=0`, `GLM54_C4_EARLY_AG=0`, or `GLM54_C4_RADIX=0` as appropriate before starting a new worker. Use `GLM54_C4_TIMING=1` for device intervals. These overrides are optional.

```bash
set -euo pipefail
export RUN=evidence/pcp_c4_replay
mkdir "$RUN"
base=adapter-das/examples/glm5.4-w4a8
export GLM54_PREFILL_53=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_IB_DISABLE=1
bash "$base/build_kernels.sh" "$RUN"
HIP_VISIBLE_DEVICES="" python3 "$base/check_c4_layout.py"
bash "$base/serve_pcp.sh" "$PWD/$RUN/glm54_c4.so" > "$RUN/serve.log" 2>&1 &
pid=$!
echo "$pid" > "$RUN/pid"
result=0
wait "$pid" || result=$?
echo "$result" > "$RUN/exit"
```

For normal C4 serving, run `bash "$base/build_kernels.sh"` once without an
output argument, then start `bash "$base/serve_pcp.sh"` from the same
working directory. The default is `./lib/glm54_c4.so`, relative to the launch
directory. Rebuild the C4 library when the plugin or DTK changes. Serving only
loads an existing artifact. If you manage the artifact separately, pass its
path as the optional argument to
`serve_pcp.sh` or use
`--additional-config '{"glm54_prefill":{"c4_library":"/absolute/path/glm54_c4.so"}}'`
with `vllm serve`. This config takes precedence over the legacy
`GLM54_C4_LIB` environment variable, then the default relative path.

On the host, enter the shared workspace and set MODEL to the same container path. Configure the container, dataset and judge image as in [PCP.md](PCP.md) and wait for 8054 to be healthy.

```bash
export RUN=evidence/pcp_c4_replay FIXTURE=evidence/glm_fixture01
export PLACEMENT=adapter-das/examples/glm5.4-w4a8/pcp_c4_08.json GLM54_CASE=c4_rr4.000_s42
export GLM54_PREFILL_53=1
bash adapter-das/examples/glm5.4-w4a8/qualify_pcp.sh
```

The client requires a fresh High-thinking HumanEval 0–7 pass on the running process. Only then does it reset the cache, prefill one untimed 131072-token shared prefix in two steps and replay four requests from the original arrival schedule. The single-case mode skips the other matrix cases and warmup batches. Review the human results, per-request tokens, scheduler_budget.json and dispatch.json. All eight ranks must complete the 2048- and 6144-row suffixes.

The resident FP8 pages use 640 bytes of allocation per physical slot for 612-byte packets, with separate BF16 index pages. Short requests retain the original computation. Prefix construction keeps the reference attention formula with 2048-row tiles and uses aligned contiguous experts to bound scratch under routing skew. Absorbed weights are formed one layer at a time. They exercise resident storage but do not qualify long-suffix numerical equivalence. The fast suffix uses BF16 MQA, absorbed FlashMLA with a separate log-sum-exp merge, full-row Lt projections for supported shapes, and aligned DeepEP with contiguous HIPC and strict Top-8 accumulation. Absorption changes rounding. Weights, placement and IPC ownership are unchanged. For the standard PCP setup, start a fresh consumer with `GLM54_C4=0`, leave `GLM54_PREFILL_53` unset and use a matching preload.

## DeepEP fixed-prefix matrix

Use the same 08 owner, placement and HIP library for the entire matrix. Set
`GLM54_PREFILL_53=1` in both shells **before** starting the server or
qualification. This mode requires C4 and enables the test-only prefix reset endpoint. The worker selects the DeepEP schedule
from its validated layout and HIP library. For serving without the test endpoint,
leave `GLM54_PREFILL_53` unset. Run `test_prefill_matrix.py`
and `check_c4_layout.py` in the image first. Run `check_prefill_ep8.sh` on eight available gfx938 devices with the built `GLM54_C4_LIB` for the synthetic LT, restore, attention and DeepEP checks. Use the matching Plugin with the tuned 08 schedule and value BMM for this check.
It compares the torch and Triton projections using the same sparse indices
and checks the actual dispatch lengths and Combine configurations for both
the original and tuned schedules. The three supported suffix
steps are 16384, 32768 and 49152 uncached tokens. With PCP8 each rank gets
2048, 4096 or 6144 rows. With the tuned 08 Plugin, the 2048-row step
uses two 1024-row waves on 16 SM. The 4096-row step uses two 2048-row
waves on 12 SM. The 6144-row step uses 1536, 2560 and 2048 rows on 16 SM.
The two larger steps use replica affinity and a delayed shared expert.

With the matching Plugin, sparse attention consumes the selected positions
in ascending logical order. This removes reduction-order variation from
atomic appends while preserving LightOp's boundary tie selection. Rebuild
the C4 library with build_kernels.sh for the gfx938 ordering kernel. If the
symbol is unavailable the Plugin uses torch.sort on the device. Different
batches or kernels can still produce different floating-point results.

For the six-case subset use the following host-side variables in place of
the single C4R4 selector above. Keep RUN, PLACEMENT, MODEL and FIXTURE set.

```bash
export GLM54_PREFILL_53=1
export GLM54_CASE=c1_rrinf_s42,c4_rr4.000_s42,c8_rr4.000_s42,c16_rr0.918_s42,c32_rrinf_s42,c64_rrinf_s42
bash adapter-das/examples/glm5.4-w4a8/qualify_pcp.sh
```

The comma-separated list selects exact, unique IDs from prefill_53.json.
A subset omits the four extra batch-size warmups. Every case still resets
the cache and prefills its own untimed shared prefix in two steps. Unset
GLM54_CASE to run all 53 cases with the original warmups. Qualification
checks a fresh High HumanEval 0–7 pass. The client matches each worker's
ordered completion receipts to the scheduler decisions, including repeated
steps at the same size, before recording a result.

Each validated two-step prefix POST records elapsed_s in prewarm.json.
It stays outside the suffix throughput window. prewarm_history.json in RUN
tracks the same live candidate across clients. Starting with sample four,
a duration at least 1.30 times the first three samples' median flags a
possible slowdown. This heuristic keeps all results. Inspect device activity
and step times before combining measurements. A slowdown present at startup
requires a comparison with a separate healthy run.
