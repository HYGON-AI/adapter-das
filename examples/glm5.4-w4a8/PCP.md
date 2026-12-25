# GLM-5.4 Channel W4A8 on vLLM 0.33

This entry point selects the v2 worker and native dual-chunk PCP partitioner with TP1, PCP8, EP8. Eight existing rank-local weight producers are storage owners. The IPC bridge imports each TP shard once and maps PCP rank to producer rank. The worker gathers dense weights, keeps the physical expert assignment, and evaluates only the local query slices. All ranks receive the same restored compressed KV and index keys. The loop's second pass shares first-pass DSA indices and adds a separate 128-token window under the same softmax.

## Reproduce the placement

Use the matching adapter and plugin in editable mode and the same gfx938 container. Work from the shared workspace containing both checkouts. Set MODEL to the original Channel INT4 W4A8 checkpoint. Reserve physical devices 0 through 7 and verify availability before starting the owner. With an active matching owner, leave it running and reuse the existing placement.

```bash
base=adapter-das/examples/glm5.4-w4a8
# Start only when the existing owner is absent. Leave running in its own terminal.
GLM54_C4=1 bash "$base/preload.sh"
```

The same frozen map and matching preload are reused across batch sizes. The active suffix schedule follows the rows in each PCP8 step. The frozen map has 33 slots on each rank at each of 75 physical MoE layers. The hottest eight experts have two copies. Hashing the position, layer and logical expert picks one copy per route. The producer converts packed CT weights into signed HIPC once. The placement digest, checkpoint metadata and producer rank are part of the binding check. Do not mix a legacy producer with the static consumer. For the standard non-C4 layout, start preload.sh and serve.sh with GLM54_C4 unset and without a static placement override.

## Qualification

Run check_long.py with LIGHTOP_MQA_LOGITS_BETA=1 and check_tier.py on a free card. check_static_layer.py additionally requires MODEL and GLM54_STATIC_MAP. check_pcp.py takes the placement path and uses eight ranks. These are correctness tests. The 147457 limit is checked against the original text config. The IPC configuration retains its legacy 8192 cap and the model computes angles from absolute positions.

```bash
# Container, same MODEL and placement as above
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RUN=evidence/pcp_candidate
export FIXTURE=evidence/glm_fixture01
# Only when this fixture has not yet been prepared
# Set GLM54_SHAREGPT_JSON to the ShareGPT file matching SOURCE_SHA in fixed_inputs.py.
python3 "$base/fixed_inputs.py" "$FIXTURE"
mkdir "$RUN"
bash "$base/serve_pcp.sh" > "$RUN/serve.log" 2>&1 &
echo $! > "$RUN/pid"
wait "$!" || echo $? > "$RUN/exit"
```

The API binds to loopback. For qualification outside the 53-case profile, set `VLLM_SERVER_DEV_MODE=1` before starting the consumer to enable the prefix reset endpoint. In another terminal on the host, after the server is ready, set MODEL to the container checkpoint path. Set RUN and FIXTURE to the same relative paths. The judge uses disposable read-only, network-disabled CPU containers with resource limits.

```bash
# Run from the host workspace containing both checkouts.
# Export CONTAINER and GLM54_WORKSPACE for the running service.
# Export GLM54_HUMANEVAL_PARQUET as an absolute path inside that container.
# Use the parquet matching SHA in gate_generate.py.
# Set GLM54_JUDGE_IMAGE to a local image containing Python 3 and standard libraries.
export PLACEMENT=adapter-das/examples/glm5.4-w4a8/pcp_c4_08.json
export RUN=evidence/pcp_candidate FIXTURE=evidence/glm_fixture01
bash adapter-das/examples/glm5.4-w4a8/qualify_pcp.sh
```

The generator verifies the High template and opening thought token on the server. Each of HumanEval/0 through HumanEval/7 must stop with a closed thought span and pass its original tests. The count of nonempty spans is reported separately. The client checks request options, score files, source fingerprints, placement and live process identity. It rechecks them before every case.

## Workload and metrics

prefill_53.json contains the observed relative request start times from the MiniMax 3.1 official_53 run in ascending request ID order. The GLM client replays those offsets via aiohttp. It uses the same ShareGPT source with a seed-42 shuffle and the GLM tokenizer. Input tokens and the client implementation differ from MiniMax. Report the SHA-256 manifest alongside the result.

Each case resets the prefix cache and sets a unique cache salt. Require two untimed prefix chunks of 65536 tokens and a timed scheduler budget of 49152. All timed requests must have exactly 147456 input tokens, 131072 cached tokens and one output token. TTFT starts at client send and ends on the first nonempty token or token ID. Net throughput divides the uncached tokens by the window from first send to last completion. The four warmups are excluded from the 53 cases and 1347 measured requests. Measurement can resume only against the same live candidate and unchanged inputs. The client writes complete.json after every case passes.
