#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float warp_reduce_sum_xor(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ void sinkhorn_4x4_warp16_fast(
    float* __restrict__ comb_out_tok,
    const float* __restrict__ mixes_tok,
    float scale2,
    const float* __restrict__ base,
    float sinkhorn_eps) {
  const int lane = threadIdx.x & 31;
  const int j = lane >> 2;
  const int k = lane & 3;
  float val = (lane < 16) ? (mixes_tok[lane + 8] * scale2 + base[lane + 8]) : -1e30f;

  float rmax = val;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
  val = (lane < 16) ? __expf(val - rmax) : 0.0f;

  float rsum = val;
  rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
  rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
  val = __fdividef(val, rsum) + sinkhorn_eps;

  float csum = val;
  csum += __shfl_xor_sync(0xffffffffu, csum, 4);
  csum += __shfl_xor_sync(0xffffffffu, csum, 8);
  val = __fdividef(val, csum + sinkhorn_eps);

#pragma unroll
  for (int it = 1; it < 20; ++it) {
    float rs = val;
    rs += __shfl_xor_sync(0xffffffffu, rs, 1);
    rs += __shfl_xor_sync(0xffffffffu, rs, 2);
    val = __fdividef(val, rs + sinkhorn_eps);

    float cs = val;
    cs += __shfl_xor_sync(0xffffffffu, cs, 4);
    cs += __shfl_xor_sync(0xffffffffu, cs, 8);
    val = __fdividef(val, cs + sinkhorn_eps);
  }
  if (lane < 16) {
    comb_out_tok[j * 4 + k] = val;
  }
}
