#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run on the host from the shared workspace containing both checkouts.
set -euo pipefail
umask 077
: "${MODEL:?set the checkpoint directory inside the container}"
: "${CONTAINER:?set the running container name}"
: "${GLM54_WORKSPACE:?set the path of this shared directory inside the container}"
: "${GLM54_HUMANEVAL_PARQUET:?set the container path of the HumanEval parquet}"
: "${GLM54_JUDGE_IMAGE:?set the local CPU judge image with Python 3}"
export CONTAINER GLM54_HUMANEVAL_PARQUET GLM54_JUDGE_IMAGE
: "${RUN:?relative path to the live candidate directory with the API pid}"
: "${FIXTURE:?relative path to the fixed_inputs.py output}"
: "${PLACEMENT:?relative path to the static placement file}"
# Keep artifacts relative so host and container can share the same arguments.
[[ "$GLM54_WORKSPACE" = /* && "$RUN" != /* && "$FIXTURE" != /* && "$PLACEMENT" != /* ]]
[[ -f "$RUN/pid" && ! -e "$RUN/exit" ]]
docker exec "$CONTAINER" test -s "$GLM54_HUMANEVAL_PARQUET"
docker image inspect "$GLM54_JUDGE_IMAGE" >/dev/null
test -s "$FIXTURE/manifest.json"
test -s "$PLACEMENT"
base=adapter-das/examples/glm5.4-w4a8
export GLM54_GATE=$RUN/human
mkdir "$GLM54_GATE"
sha256sum adapter-das/hcu_adapter/features/glm54/*.py \
  vllm-plugin-das/adapter_extension/src/hcu_vllm_das/parallel/glm54*.py \
  "$base"/{serve_pcp.sh,runtime.sh,gate_*.py} "$PLACEMENT" "$RUN/pid" > "$GLM54_GATE/candidate.sha256"
if [[ "${GLM54_PREFILL_53:-0}" == 1 || "${GLM54_CASE:-}" == c4_rr4.000_s42 ]]; then
    docker exec "$CONTAINER" python3 -c 'from hcu_vllm_das.parallel.glm54_c4_lib import library_path; print(library_path())' > "$GLM54_GATE/c4.path"
    docker exec "$CONTAINER" sha256sum "$(cat "$GLM54_GATE/c4.path")" |
        cut -d' ' -f1 > "$GLM54_GATE/c4.sha256"
    sha256sum "$base"/{bench_prefill.py,fixed_inputs.py,prefill_53.json,qualify_pcp.sh} \
      vllm-plugin-das/adapter_extension/src/hcu_vllm_das/csrc/glm54_c4.hip \
      "$GLM54_GATE/c4.path" "$GLM54_GATE/c4.sha256" >> "$GLM54_GATE/candidate.sha256"
    if [[ "${GLM54_PREFILL_53:-0}" == 1 ]]; then
        test "$(sha256sum "$PLACEMENT" | cut -d' ' -f1)" = 0af5bebc99053a1b83e987d143707a567f1f92cc1cef784a70cc9b62a971adf9
        docker exec "$CONTAINER" cat "/proc/$(cat "$RUN/pid")/environ" | tr '\0' '\n' |
            grep -E '^(GLM54_(PREFILL_53|MLS_LIB|MLS_COMPACT|STATIC_MAP|C4[^=]*|HOST_KV|FP8_WIRE)|NCCL_IB_DISABLE|GPU_MAX_HW_QUEUES|HIP_VISIBLE_DEVICES)=' |
            sort > "$GLM54_GATE/server_env.txt"
        grep -qx 'GLM54_PREFILL_53=1' "$GLM54_GATE/server_env.txt"
        sha256sum "$GLM54_GATE/server_env.txt" >> "$GLM54_GATE/candidate.sha256"
    elif [[ -e "$RUN/glm54_mls.so" ]]; then
        sha256sum "$RUN/glm54_mls.so" \
          vllm-plugin-das/adapter_extension/src/hcu_vllm_das/csrc/{glm54_mls.hip,build_glm54_mls.py} \
          >> "$GLM54_GATE/candidate.sha256"
    fi
fi
client=(docker exec -e GLM54_PREFILL_53="${GLM54_PREFILL_53:-0}" -e GLM54_CASE="${GLM54_CASE:-}" -w "$GLM54_WORKSPACE" -e MODEL="$MODEL" -e GLM54_GATE="$GLM54_GATE"
        -e GLM54_HUMANEVAL_PARQUET="$GLM54_HUMANEVAL_PARQUET"
        -e HIP_VISIBLE_DEVICES="" -e OMP_NUM_THREADS=1 "$CONTAINER")
"${client[@]}" curl -fsS --max-time 5 http://127.0.0.1:8054/health
result=0
"${client[@]}" python3 -u "$base/gate_generate.py" >"$GLM54_GATE/generate.log" 2>&1 || result=$?
echo "$result" > "$GLM54_GATE/generate.exit"
[[ "$result" = 0 ]]
python3 -u "$base/gate_score.py" | tee "$GLM54_GATE/judge.log"
sha256sum --status -c "$GLM54_GATE/candidate.sha256"
"${client[@]}" python3 -u "$base/bench_prefill.py" "$RUN" "$FIXTURE" | tee "$RUN/bench.log"
