#pragma once
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>

#include "mixed_gemm.cuh"
#include <cmath>

namespace flash_projection {

template <bool C4>
int init_projection() {
  using TKernel = MixedProjection<C4>;
  auto e = cudaFuncSetAttribute(
      cutlass::device_kernel<TKernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, TKernel::SharedStorageSize);
  return int(e);
}

template <bool C4, class Buffers>
int launch_projection(Buffers const* b, cudaStream_t st, int rows) {
  if (rows < 1 || rows > 16 || (rows & (rows - 1))) return int(cudaErrorInvalidValue);
  ProjectionOutputs emit{};
  emit.main_state = (float*)b->main_state;
  emit.main_state_row = (int*)b->state_rows;
  emit.win_y2 = (float*)b->win;
  if constexpr (C4) {
    emit.idx_state = (float*)b->index_state;
    emit.idx_state_row = (int*)b->state_rows;
    emit.w64 = (float*)b->weights;
    emit.w64_scale = 1.f / std::sqrt(8192.f);
  }

  QueryNormParams query_norm{};
  query_norm.gamma = (const float*)b->gamma;
  query_norm.payload = (uint8_t*)b->q_fp8;
  query_norm.scales = (float*)b->q_scale;
  query_norm.event = static_cast<unsigned int*>(b->event);
  query_norm.eps = 1e-6f;

  return int(MixedProjection<C4>::run(
      (__nv_bfloat16*)b->projection_out,
      rows,
      (__nv_fp8_e4m3*)b->hidden_fp8,
      (__nv_fp8_e4m3*)b->w_qkv,
      (float*)b->hidden_scale,
      (float*)b->s_qkv,
      (__nv_bfloat16*)b->hidden,
      (__nv_bfloat16*)b->w_compress,
      emit,
      st,
      query_norm));
}

}  // namespace flash_projection
