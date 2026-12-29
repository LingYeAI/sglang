#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace flash_query_norm {

struct QueryNormScratch {
  float partial[8];
  float row_value;
};

// C4 uses the scalar reduction order of the standalone normalization.
template <int kHiddenSize, int kBarrierId>
__device__ void qnorm_quant_row_256(
    const __nv_bfloat16* __restrict__ input,
    int64_t input_stride,
    const float* __restrict__ gamma,
    float eps,
    uint8_t* __restrict__ output,
    int64_t output_stride,
    float* __restrict__ scales,
    int row,
    int tid,
    QueryNormScratch& scratch) {
  static_assert(kHiddenSize == 1024 || kHiddenSize == 1536);
  constexpr int kThreads = 256;
  constexpr int kElements = kHiddenSize / kThreads;
  const int lane = tid & 31, warp = tid >> 5;
  float values[kElements];
  float sum = 0.0f;
  if constexpr (kHiddenSize == 1024) {
#pragma unroll
    for (int i = 0; i < kElements; ++i)
      values[i] = __bfloat162float(input[int64_t(row) * input_stride + tid + i * kThreads]);
    // The 1024-wide reduction uses 128 contiguous vec8 lanes, while all 256
    // threads keep their original strided values for the unchanged output tail.
    if (tid < 128) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float value = __bfloat162float(input[int64_t(row) * input_stride + tid * 8 + i]);
        sum += value * value;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kElements; ++i) {
      values[i] = __bfloat162float(input[int64_t(row) * input_stride + tid + i * kThreads]);
      sum += values[i] * values[i];
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  if (lane == 0) scratch.partial[warp] = sum;
  __ppu_barrier_sync(kBarrierId, 256);
  if constexpr (kHiddenSize == 1024) {
    if (warp == 0) {
      float total = lane < 4 ? scratch.partial[lane] : 0.0f;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_xor_sync(0xffffffffu, total, offset);
      if (lane == 0) scratch.row_value = rsqrtf(total / float(kHiddenSize) + eps);
    }
  } else {
    if (tid == 0) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        total += scratch.partial[i];
      scratch.row_value = rsqrtf(total / float(kHiddenSize) + eps);
    }
  }
  __ppu_barrier_sync(kBarrierId, 256);
  const float rstd = scratch.row_value;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElements; ++i) {
    values[i] = __bfloat162float(__float2bfloat16_rn((values[i] * rstd) * gamma[tid + i * kThreads]));
    amax = fmaxf(amax, fabsf(values[i]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  if (lane == 0) scratch.partial[warp] = amax;
  __ppu_barrier_sync(kBarrierId, 256);
  if (tid == 0) {
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      maximum = fmaxf(maximum, scratch.partial[i]);
    const float scale = __fmul_rn(maximum, 1.0f / 448.0f);

    scales[row] = scale;
    scratch.row_value = scale == 0.0f ? 0.0f : 1.0f / scale;
  }
  __ppu_barrier_sync(kBarrierId, 256);
#pragma unroll
  for (int i = 0; i < kElements; ++i)
    output[int64_t(row) * output_stride + tid + i * kThreads] = __nv_fp8_e4m3(values[i] * scratch.row_value).__x;
}

// C128 uses contiguous four-element loads per lane.
template <int kBarrierId>
__device__ void qnorm_quant_1024_fast(
    const __nv_bfloat16* __restrict__ input,
    int64_t input_stride,
    const float* __restrict__ gamma,
    float eps,
    uint8_t* __restrict__ output,
    int64_t output_stride,
    float* __restrict__ scales,
    int row,
    int tid,
    QueryNormScratch& scratch) {
  const int lane = tid & 31, warp = tid >> 5;

  float vals[4];
  float sum = 0.0f;
  const uint2 u = *reinterpret_cast<const uint2*>(input + int64_t(row) * input_stride + tid * 4);
  const uint32_t w[2] = {u.x, u.y};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float a = __uint_as_float(w[i] << 16);
    const float b = __uint_as_float(w[i] & 0xffff0000u);
    vals[2 * i] = a;
    vals[2 * i + 1] = b;
    sum += a * a + b * b;
  }
  const float4 g0 = *reinterpret_cast<const float4*>(gamma + tid * 4);
  const float gvals[4] = {g0.x, g0.y, g0.z, g0.w};

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  }
  if (lane == 0) scratch.partial[warp] = sum;
  __ppu_barrier_sync(kBarrierId, 256);

  float p = scratch.partial[lane & 7];
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    p += __shfl_xor_sync(0xffffffffu, p, offset);
  }
  const float rstd = rsqrtf(p / 1024.0f + eps);

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = __bfloat162float(__float2bfloat16_rn((vals[i] * rstd) * gvals[i]));
    amax = fmaxf(amax, fabsf(vals[i]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  }
  // Retire every warp's sum read before reusing the shared tile.
  __ppu_barrier_sync(kBarrierId, 256);
  if (lane == 0) scratch.partial[warp] = amax;
  __ppu_barrier_sync(kBarrierId, 256);

  float maximum = scratch.partial[lane & 7];
#pragma unroll
  for (int offset = 4; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  }
  const float scale = __fmul_rn(maximum, 1.0f / 448.0f);

  if (tid == 0) scales[row] = scale;
  const float inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);
  const uint32_t two0 = __nv_cvt_float2_to_fp8x2(make_float2(vals[0] * inv, vals[1] * inv), __NV_SATFINITE, __NV_E4M3);
  const uint32_t two1 = __nv_cvt_float2_to_fp8x2(make_float2(vals[2] * inv, vals[3] * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(output + int64_t(row) * output_stride + tid * 4) = two0 | (two1 << 16);
}

}  // namespace flash_query_norm
