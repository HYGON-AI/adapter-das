#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/runtime.sh"
exec torchrun --standalone --nproc-per-node=8 probe.py
