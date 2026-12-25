# GLM-5.4 W4A8 PCP8+EP8 C4R4 replay

Use the original [PCP setup](PCP.md), its static HIPC preload, the matching plugin checkout and vLLM 0.33 on gfx938. The candidate is opt-in. Run these commands in separate terminals from the same bind-mounted workspace. Choose a fresh RUN for each attempt. Verify that the only existing card users are the eight matching producers and the loopback API port 8054 is free.

Inside the container at /workspace/glm54, set MODEL to the checkpoint. Keep the matching owner on port 8053 alive.

## Communication candidate 08

The example below uses the 08 placement in [pcp_c4_08.json](pcp_c4_08.json). Its SHA-256 is `0af5bebc99053a1b83e987d143707a567f1f92cc1cef784a70cc9b62a971adf9`. This map was fitted to estimated per-expert counts from a previous 2048-row C4R4 suffix. It is workload-specific. The producer and consumer both bind the layout digest. To reproduce on an empty node, start the PCP preload with the same absolute GLM54_STATIC_MAP as the consumer. On nmz105 the matching owner was started with an identical copy at evidence/hipc_owner02/static.json. Set PLACEMENT to the same file relative to the host workspace.

GLM54_C4_EARLY_AG=1 starts the index and KV gathers before MQA on the 21 indexed suffix slots. GLM54_C4_EP_SCHEDULE=1 uses the compiled Top-8 selector, independent layout buffers for the two 1024-row waves, and a delayed shared MLP for the three 2048-row waves. Only the 6144-row suffix prefers already required peers when choosing between copies. The EP flag defaults to 0 for compatibility with earlier HIP libraries. The timing flag records device intervals without Torch profiler. For the 07 baseline use the original placement in PCP.md with its corresponding preload, set both communication flags to 0, and retain the timing flag.

```bash
set -euo pipefail
export RUN=evidence/pcp_c4_replay
mkdir "$RUN"
base=adapter-das/examples/glm5.4-w4a8
pl=vllm-plugin-das/adapter_extension/src/hcu_vllm_das
export GLM54_C4=1 GLM54_C4_LIB="$PWD/$RUN/glm54_c4.so"
export GLM54_STATIC_MAP="$PWD/$base/pcp_c4_08.json"
export GLM54_C4_EARLY_AG=1 GLM54_C4_EP_SCHEDULE=1 GLM54_C4_TIMING=1 NCCL_IB_DISABLE=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NCCL_IB_DISABLE=1
hipcc -O3 -std=c++17 -ffp-contract=off -fno-fast-math --offload-arch=gfx938 -shared -fPIC "$pl/csrc/glm54_c4.hip" -o "$GLM54_C4_LIB"
HIP_VISIBLE_DEVICES="" python3 "$base/check_c4_layout.py"
bash "$base/serve_pcp.sh" > "$RUN/serve.log" 2>&1 &
pid=$!
echo "$pid" > "$RUN/pid"
result=0
wait "$pid" || result=$?
echo "$result" > "$RUN/exit"
```

On the host in /public/share/xiesl-glm54/glm54, set MODEL to the same container path and wait for 8054 to be healthy.

```bash
export RUN=evidence/pcp_c4_replay FIXTURE=evidence/glm_fixture01
export PLACEMENT=adapter-das/examples/glm5.4-w4a8/pcp_c4_08.json GLM54_CASE=c4_rr4.000_s42
bash adapter-das/examples/glm5.4-w4a8/qualify_pcp.sh
```

The client requires a fresh High-thinking HumanEval 0–7 pass on the running process. Only then does it reset the cache, prefill one untimed 131072-token shared prefix in two steps and replay four requests from the original arrival schedule. The single-case mode skips the other matrix cases and warmup batches. Review the human results, per-request tokens, scheduler_budget.json and dispatch.json. All eight ranks must complete the 2048- and 6144-row suffixes.

The resident FP8 pages use 640 bytes of allocation per physical slot for 612-byte packets, with separate BF16 index pages. Short requests retain the original computation. Prefix construction keeps the reference attention formula with 2048-row tiles and uses aligned contiguous experts to bound scratch under routing skew. Absorbed weights are formed one layer at a time. They exercise resident storage but do not qualify long-suffix numerical equivalence. The fast suffix uses BF16 MQA, absorbed FlashMLA with a separate log-sum-exp merge, full-row Lt projections for supported shapes, and aligned DeepEP with contiguous HIPC and strict Top-8 accumulation. Absorption changes rounding. Weights, placement and IPC ownership are unchanged. Unset GLM54_C4, GLM54_C4_LIB and GLM54_CASE on a fresh consumer to restore the standard PCP setup.

## DeepEP fixed-prefix matrix

Use the same 08 owner, placement and HIP library for the entire matrix. Set
`GLM54_PREFILL_53=1` in both shells **before** starting the server or
qualification. This mode enables the 08 communication options and Radix,
and clears the MegaMoE settings in the consumer. Run `test_prefill_matrix.py`
and `check_c4_layout.py` in the image first. The three supported suffix
steps are 16384, 32768 and 49152 uncached tokens. With PCP8 each rank gets
2048, 4096 or 6144 rows. The latter two use 2048-row DeepEP waves, 12 SM,
replica affinity and a delayed shared expert. The 2048-row step retains
the 16-SM two-wave schedule.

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
