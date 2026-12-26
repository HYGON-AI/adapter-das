#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Both replay launchers consume the static preload in physical rank order.
glm54_replay_devices() {
    local expected=0,1,2,3,4,5,6,7 name
    for name in HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
        if [[ ${!name-$expected} != "$expected" ]]; then
            printf 'GLM54 replay requires %s=%s to match the preload, got "%s"\n' \
                "$name" "$expected" "${!name}" >&2
            return 2
        fi
    done
    export HIP_VISIBLE_DEVICES="$expected"
}
glm54_replay_devices
