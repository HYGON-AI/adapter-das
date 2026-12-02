// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <hip/hip_bfloat16.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include "ordered_rmsnorm.cuh"

namespace sglang_hygon {
namespace host = sglang::host;
using BF16 = hip_bfloat16;

struct OrderedNormParams {
  const BF16* x;
  const BF16* weight;
  const BF16* scale;
  const BF16* residual;
  BF16* out;
  int64_t rows;
  int width;
  int64_t sequence;
  int64_t scale_stride;
  float inverse_width;
  float eps;
};

template<int StaticWidth, int Lanes, bool Vectorized, bool Scale, bool Residual>
__global__ void ordered_norm_kernel(OrderedNormParams p) {
  const int width = StaticWidth > 0 ? StaticWidth : p.width;
  const int lane = threadIdx.x;
  const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= p.rows) return;

  const auto* x = p.x + row * width;
  float partial[4] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (Vectorized) {
    #pragma unroll
    for (int i = lane; i < width / 4; i += Lanes) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float v = float(x[4 * i + j]);
        partial[j] = __fadd_rn(partial[j], __fmul_rn(v, v));
      }
    }
  } else {
    // The scalar reduction has at most two values per lane for widths 64–127.
    const float first = float(x[lane]);
    partial[0] = __fmul_rn(first, first);
    if (lane + Lanes < width) {
      const float second = float(x[lane + Lanes]);
      partial[1] = __fmul_rn(second, second);
    }
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(partial[0], partial[1]), partial[2]), partial[3]);
  // The generic path uses the same host-rounded mean factor as ATen.
  const float inverse_width = StaticWidth > 0 ? 1.f / StaticWidth : p.inverse_width;
  const float rstd = ordered_rmsnorm_rstd<Lanes>(sum, inverse_width, p.eps);

  constexpr int ElementsPerLane = Vectorized ? 4 : 1;
  const auto* scale = Scale ? p.scale + (row / p.sequence) * p.scale_stride : nullptr;
  #pragma unroll
  for (int i = lane; i < width / ElementsPerLane; i += Lanes) {
    #pragma unroll
    for (int j = 0; j < ElementsPerLane; ++j) {
      const int col = ElementsPerLane * i + j;
      auto y = rmsnorm_cast_before_weight(float(x[col]), rstd, p.weight[col]);
      if constexpr (Scale) {
        y = BF16(__fmul_rn(float(y), float(scale[col])));
      }
      if constexpr (Residual) {
        y = BF16(__fadd_rn(float(p.residual[row * width + col]), float(y)));
      }
      p.out[row * width + col] = y;
    }
  }
}

template<int Width, int Lanes, bool Vectorized, bool Scale, bool Residual>
inline void launch_ordered_norm(OrderedNormParams p, DLDevice device) {
  constexpr int RowsPerBlock = 256 / Lanes;
  sglang::host::LaunchKernel(
      (p.rows + RowsPerBlock - 1) / RowsPerBlock, dim3(Lanes, RowsPerBlock), device)(
      ordered_norm_kernel<Width, Lanes, Vectorized, Scale, Residual>, p);
}

template<bool Scale = false, bool Residual = false>
inline void dispatch_ordered_norm(OrderedNormParams p, DLDevice device) {
  CHECK_HOST(p.width >= 64 &&
             (p.width < 128 || (p.width <= 8128 && p.width % 4 == 0)))
      << "unsupported RMSNorm width";
  if (p.width == 128) {
    launch_ordered_norm<128, 32, true, Scale, Residual>(p, device);
  } else if (p.width == 3840) {
    launch_ordered_norm<3840, 64, true, Scale, Residual>(p, device);
  } else if (p.width < 128) {
    launch_ordered_norm<0, 64, false, Scale, Residual>(p, device);
  } else if (p.width < 256) {
    launch_ordered_norm<0, 32, true, Scale, Residual>(p, device);
  } else {
    launch_ordered_norm<0, 64, true, Scale, Residual>(p, device);
  }
}

inline OrderedNormParams ordered_norm_params(
    tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView out, double eps) {
  using namespace sglang::host;
  auto rows = SymbolicSize{"rows"}, width = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLROCM, kDLCUDA>();
  TensorMatcher({rows, width}).with_dtype<sglang::bf16_t>().with_device(device).verify(x).verify(out);
  TensorMatcher({width}).with_dtype<sglang::bf16_t>().with_device(device).verify(weight);
  return {static_cast<const BF16*>(x.data_ptr()), static_cast<const BF16*>(weight.data_ptr()),
          nullptr, nullptr, static_cast<BF16*>(out.data_ptr()),
          rows.unwrap(), static_cast<int>(width.unwrap()), 0, 0,
          1.f / static_cast<float>(width.unwrap()), static_cast<float>(eps)};
}

inline void rmsnorm_cast_before_weight_bitexact(
    tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView out, double eps) {
  dispatch_ordered_norm(ordered_norm_params(x, weight, out, eps), x.device());
}

constexpr int kPointwiseThreads = 256;

__global__ void rmsnorm_square_kernel(const BF16* x, float* squared, unsigned int elements) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const float v = float(x[index]);
  squared[index] = __fmul_rn(v, v);
}

__global__ void rmsnorm_normalize_kernel(
    OrderedNormParams p, const float* mean, unsigned int elements) {
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const unsigned int row = index / p.width;
  const unsigned int col = index - row * p.width;
  const float rstd = rmsnorm_rstd_from_mean(mean[row], p.eps);
  p.out[index] = rmsnorm_cast_before_weight(float(p.x[index]), rstd, p.weight[col]);
}

inline void rmsnorm_square(tvm::ffi::TensorView x, tvm::ffi::TensorView squared) {
  using namespace sglang::host;
  auto rows = SymbolicSize{"rows"}, width = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLROCM, kDLCUDA>();
  TensorMatcher({rows, width}).with_dtype<sglang::bf16_t>().with_device(device).verify(x);
  TensorMatcher({rows, width}).with_dtype<float>().with_device(device).verify(squared);
  const auto elements = static_cast<unsigned int>(rows.unwrap() * width.unwrap());
  LaunchKernel((elements + kPointwiseThreads - 1) / kPointwiseThreads, kPointwiseThreads, x.device())(
      rmsnorm_square_kernel, static_cast<const BF16*>(x.data_ptr()),
      static_cast<float*>(squared.data_ptr()), elements);
}

inline void rmsnorm_normalize(
    tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView mean,
    tvm::ffi::TensorView out, double eps) {
  using namespace sglang::host;
  auto p = ordered_norm_params(x, weight, out, eps);
  auto device = SymbolicDevice{};
  device.set_options<kDLROCM, kDLCUDA>();
  TensorMatcher({p.rows, p.width}).with_device(device).verify(x);
  TensorMatcher({p.rows}).with_dtype<float>().with_device(device).verify(mean);
  const auto elements = static_cast<unsigned int>(p.rows * p.width);
  LaunchKernel((elements + kPointwiseThreads - 1) / kPointwiseThreads, kPointwiseThreads, x.device())(
      rmsnorm_normalize_kernel, p, static_cast<const float*>(mean.data_ptr()), elements);
}

inline void rmsnorm_cast_before_weight_scale_bitexact(
    tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView scale,
    tvm::ffi::TensorView residual, tvm::ffi::TensorView out, int64_t sequence,
    bool has_residual, double eps) {
  using namespace sglang::host;
  auto p = ordered_norm_params(x, weight, out, eps);
  CHECK_HOST(sequence > 0 && p.rows % sequence == 0)
      << "unsupported RMSNorm scale shape";
  auto stride = SymbolicSize{"stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLROCM, kDLCUDA>();
  TensorMatcher({p.rows, p.width}).with_device(device).verify(x);
  TensorMatcher({p.rows / sequence, p.width}).with_strides({stride, 1})
      .with_dtype<sglang::bf16_t>().with_device(device).verify(scale);
  p.scale = static_cast<const BF16*>(scale.data_ptr());
  p.sequence = sequence;
  p.scale_stride = scale.stride(0);
  if (has_residual) {
    TensorMatcher({p.rows, p.width}).with_dtype<sglang::bf16_t>().with_device(device).verify(residual);
    p.residual = static_cast<const BF16*>(residual.data_ptr());
    dispatch_ordered_norm<true, true>(p, x.device());
  } else {
    dispatch_ordered_norm<true>(p, x.device());
  }
}

}  // namespace sglang_hygon
