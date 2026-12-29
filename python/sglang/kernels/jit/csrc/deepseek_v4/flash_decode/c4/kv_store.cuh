#pragma once
#include "../rope_cache.cuh"
#include "page_layout.cuh"

namespace flash_kv::geometry {
using deepseek_v4::fp8::cast_to_ue8m0;
using deepseek_v4::fp8::inv_scale_ue8m0;
using deepseek_v4::fp8::pack_fp8;
template <class P>
__device__ __forceinline__ void store512_128(P const& p, int row, int tid, char* smem) {
  using namespace device;
  const int lane = tid & 31, warp = tid >> 5;
  int position;
  int64_t destination;
  if (row >= int(p.num_tokens)) return;
  const auto plan = static_cast<const device::compress::DecodePlan*>(p.handle)[row];
  if (plan.seq_len % p.compress_ratio) return;
  position = plan.seq_len - p.compress_ratio;
  destination = p.out_loc_is_int32 ? reinterpret_cast<const int32_t*>(p.out_loc)[row] : p.out_loc[row];
  if (destination < 0) return;
  float input[2][2], weight[2][2];
  auto partial = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tx = tid + half * 128;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      input[half][i] = static_cast<const float*>(p.input)[int64_t(row) * 512 + tx * 2 + i];
      weight[half][i] = static_cast<const float*>(p.weight)[tx * 2 + i];
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      sum += input[half][i] * input[half][i];
    const float warp_sum = warp::reduce_sum(sum);
    if (lane == 0) partial[warp + half * 4] = warp_sum;
  }
  __syncthreads();
  const float sum = warp::reduce_sum<8>(partial[lane % 8]);
  const float norm = math::rsqrt(sum / 512 + p.eps);
  if (destination < 0) return;
  using Layout = CompressedPageLayout<6>;
  const auto values = p.kvcache + Layout::value_offset(destination);
  const auto scales = p.kvcache + Layout::scale_offset(destination);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int tx = tid + half * 128, virtual_warp = warp + half * 4;
    float data[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      data[i] = input[half][i] * norm * weight[half][i];
    if (virtual_warp == 7) {
      const float* frequency = p.freqs_cis + int64_t(position) * 64 + lane * 2;
      const float real = data[0] * frequency[0] - data[1] * frequency[1];
      const float imag = data[0] * frequency[1] + data[1] * frequency[0];
      reinterpret_cast<bf16x2_t*>(values + 448)[lane] = cast<bf16x2_t>(fp32x2_t{real, imag});
    } else {
      const float x = cast<float>(cast<bf16_t>(data[0]));
      const float y = cast<float>(cast<bf16_t>(data[1]));
      const float maximum = warp::reduce_max(fmaxf(fabs(x), fabs(y)));
      const auto scale = cast_to_ue8m0(fmaxf(1e-4f, maximum) / math::FP8_E4M3_MAX);
      const auto inverse = inv_scale_ue8m0(scale);
      reinterpret_cast<fp8x2_e4m3_t*>(values)[tx] = pack_fp8(x * inverse, y * inverse);
      if (lane == 0) scales[virtual_warp] = scale;
    }
  }
}
}  // namespace flash_kv::geometry
