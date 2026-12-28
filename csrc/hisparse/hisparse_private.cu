// SPDX-License-Identifier: Apache-2.0
// Core 0.36 owns _C_cache_ops. Keep the HCU large-union implementation
// independently loadable even when all upstream schemas are already present.
#define HCU_HISPARSE_PRIVATE
#include "hisparse_cpp.cu"
