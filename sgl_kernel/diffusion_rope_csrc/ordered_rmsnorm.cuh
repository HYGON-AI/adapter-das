// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/utils.cuh>

namespace sglang_hygon {

SGL_DEVICE float rmsnorm_rstd_from_mean(float mean, float eps) {
  const float arg = __fadd_rn(mean, eps);
  return static_cast<float>(::rsqrt(static_cast<double>(arg)));
}

template <int Lanes>
SGL_DEVICE float ordered_rmsnorm_rstd(float sum, float inverse_width, float eps) {
  for (int offset = 1; offset < Lanes; offset <<= 1) {
    sum = __fadd_rn(sum, __shfl_down(sum, offset, Lanes));
  }
  sum = __shfl(sum, 0, Lanes);
  return rmsnorm_rstd_from_mean(__fmul_rn(sum, inverse_width), eps);
}

template <class T>
SGL_DEVICE T rmsnorm_cast_before_weight(float x, float rstd, T weight) {
  const auto normalized = T(__fmul_rn(x, rstd));
  return T(__fmul_rn(float(normalized), float(weight)));
}

}  // namespace sglang_hygon
