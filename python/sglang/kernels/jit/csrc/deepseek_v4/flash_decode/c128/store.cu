#include "../rope_cache.cuh"
#include "common.h"
#include <cfloat>

namespace sail_c128 {

namespace fm = flash_kv;

struct C128PlanD {
  int32_t seq_len;
  int32_t write_loc;
  int32_t read_page_0;
  int32_t read_page_1;
};

// SWA and compressed KV target disjoint pages and share the same input fence.
// Each compressed row has two independent reductions of 64 positions.
__global__ __launch_bounds__(256, 4) void compressed_kv_kernel(
    const float* __restrict__ state,
    const float* __restrict__ score_bias,
    const C128PlanD* __restrict__ plan_d,
    const float* __restrict__ norm_weight,
    const float* __restrict__ freqs_cis,
    const int64_t* __restrict__ out_loc_arr,
    float2* __restrict__ scratch,
    unsigned int* __restrict__ wb_done,
    uint8_t* __restrict__ kvcache,
    fm::rope::FusedKNormRopeFlashMLAParams window) {
  using namespace sglang::device;
  using fm::bf16_t;
  using fm::bf16x2_t;
  using fm::fp32x2_t;
  using fm::fp8x2_e4m3_t;
  using sglang::deepseek_v4::fp8::cast_to_ue8m0;
  using sglang::deepseek_v4::fp8::inv_scale_ue8m0;
  using sglang::deepseek_v4::fp8::pack_fp8;

  if (blockIdx.x >= 2 * window.batch_size) {
    __shared__ float sums[8];
    fm::rope::fused_k_norm_rope_flashmla<__nv_bfloat16, 512, 64, int64_t, 8, false>(
        window, blockIdx.x - 2 * window.batch_size, reinterpret_cast<char*>(sums));
    return;
  }
  const uint32_t bid = blockIdx.x >> 1;
  const uint32_t grp = blockIdx.x & 1;
  const auto plan = plan_d[bid];
  if (plan.write_loc < 0 || (plan.write_loc & 127) != 127 || plan.seq_len <= 0 || (plan.seq_len & 127) != 0) return;
  const int64_t out_loc = out_loc_arr[bid];
  if (out_loc < 0) return;

  const uint32_t ltx = threadIdx.x;
  const float* kv_buf = state + int64_t(plan.read_page_1) * (128 * 1024);
  const int r_base = int(grp) * 64;

  float mv0 = -FLT_MAX, mv1 = -FLT_MAX;
  float se0 = 0.0f, sp0 = 0.0f;
  float se1 = 0.0f, sp1 = 0.0f;

  for (int rb = 0; rb < 64; rb += 8) {
    float2 kv[8], sc[8], bi[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = r_base + rb + k;
      kv[k] = reinterpret_cast<const float2*>(kv_buf + r * 1024)[ltx];
      sc[k] = reinterpret_cast<const float2*>(kv_buf + r * 1024 + 512)[ltx];
      bi[k] = reinterpret_cast<const float2*>(score_bias + r * 512)[ltx];
    }
    float bmax0 = sc[0].x + bi[0].x;
    float bmax1 = sc[0].y + bi[0].y;
#pragma unroll
    for (int k = 1; k < 8; ++k) {
      bmax0 = fmaxf(bmax0, sc[k].x + bi[k].x);
      bmax1 = fmaxf(bmax1, sc[k].y + bi[k].y);
    }
    const float nmax0 = fmaxf(mv0, bmax0);
    const float nmax1 = fmaxf(mv1, bmax1);
    const float resc0 = (rb == 0) ? 0.0f : __expf(mv0 - nmax0);
    const float resc1 = (rb == 0) ? 0.0f : __expf(mv1 - nmax1);
    se0 *= resc0;
    sp0 *= resc0;
    mv0 = nmax0;
    se1 *= resc1;
    sp1 *= resc1;
    mv1 = nmax1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float e0 = __expf((sc[k].x + bi[k].x) - mv0);
      const float e1 = __expf((sc[k].y + bi[k].y) - mv1);
      se0 += e0;
      sp0 += kv[k].x * e0;
      se1 += e1;
      sp1 += kv[k].y * e1;
    }
  }

  const size_t self_base = (size_t(bid) * 2 + size_t(grp)) * (3 * 256) + size_t(ltx);
  scratch[self_base + 0] = make_float2(mv0, mv1);
  scratch[self_base + 256] = make_float2(se0, se1);
  scratch[self_base + 512] = make_float2(sp0, sp1);

  __syncthreads();
  __threadfence();

  __shared__ unsigned int s_done;
  if (ltx == 0) {
    s_done = atomicAdd(wb_done + bid, 1u);
  }
  __syncthreads();
  if (s_done != 1u) return;

  if (ltx == 0) wb_done[bid] = 0u;

  const size_t peer_base = (size_t(bid) * 2 + size_t(grp ^ 1)) * (3 * 256) + size_t(ltx);
  const float2 pmv = __ldcg(scratch + peer_base + 0);
  const float2 pse = __ldcg(scratch + peer_base + 256);
  const float2 psp = __ldcg(scratch + peer_base + 512);

  const float gm0 = fmaxf(mv0, pmv.x);
  const float gm1 = fmaxf(mv1, pmv.y);
  const float s_w0 = __expf(mv0 - gm0), p_w0 = __expf(pmv.x - gm0);
  const float s_w1 = __expf(mv1 - gm1), p_w1 = __expf(pmv.y - gm1);
  // Keep the same FMA order whichever CTA publishes its partials last.
  auto merge = [grp](float a, float b, float wa, float wb) {
    return grp == 0 ? __fmaf_rn(a, wa, __fmul_rn(b, wb)) : __fmaf_rn(b, wb, __fmul_rn(a, wa));
  };
  float d0 = merge(sp0, psp.x, s_w0, p_w0) / merge(se0, pse.x, s_w0, p_w0);
  float d1 = merge(sp1, psp.y, s_w1, p_w1) / merge(se1, pse.y, s_w1, p_w1);

  __shared__ float partial_sums[8];
  const uint32_t warp_id = ltx >> 5;
  const uint32_t lane_id = ltx & 31;

  float ss = d0 * d0 + d1 * d1;
  ss = warp::reduce_sum(ss);
  if (lane_id == 0) partial_sums[warp_id] = ss;
  __syncthreads();
  ss = warp::reduce_sum<8>(partial_sums[lane_id & 7]);
  const float norm_factor = rsqrtf(ss / 512.0f + 1e-6f);

  const float2 w2 = reinterpret_cast<const float2*>(norm_weight)[ltx];
  d0 = d0 * norm_factor * w2.x;
  d1 = d1 * norm_factor * w2.y;

  constexpr int64_t kPageBytes = 1728;
  const int64_t page = out_loc >> 1;
  const int64_t offset = out_loc & 1;
  uint8_t* page_ptr = kvcache + page * kPageBytes;
  uint8_t* value_ptr = page_ptr + offset * 576;

  if (warp_id == 7) {
    const int32_t pos = plan.seq_len - 128;
    const float2 freq = reinterpret_cast<const float2*>(freqs_cis + int64_t(pos) * 64)[lane_id];
    const float out_re = d0 * freq.x - d1 * freq.y;
    const float out_im = d0 * freq.y + d1 * freq.x;
    reinterpret_cast<bf16x2_t*>(value_ptr + 448)[lane_id] = cast<bf16x2_t>(fp32x2_t{out_re, out_im});
  } else {
    const float x = cast<float>(cast<bf16_t>(d0));
    const float y = cast<float>(cast<bf16_t>(d1));
    const float abs_max = warp::reduce_max(fmaxf(fabsf(x), fabsf(y)));
    const float scale_raw = fmaxf(1e-4f, abs_max) / 448.0f;
    const uint8_t scale_ue8m0 = cast_to_ue8m0(scale_raw);
    const float inv_scale = inv_scale_ue8m0(scale_ue8m0);
    const auto result = pack_fp8(x * inv_scale, y * inv_scale);
    reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[ltx] = result;
    if (lane_id == 0) {
      uint8_t* scale_ptr = page_ptr + (576 << 1) + offset * 8;
      scale_ptr[warp_id] = scale_ue8m0;
    }
  }
}

extern "C" int launch_compressed_kv(Buffers const* b, cudaStream_t st, int rows) {
  fm::rope::FusedKNormRopeFlashMLAParams wp{};
  wp.kv = b->win;
  wp.kv_weight = b->win_norm;
  wp.freqs_cis = (const float*)b->freqs;
  wp.positions = b->positions;
  wp.out_loc = (const int32_t*)b->swa_dst;
  wp.kvcache = (uint8_t*)b->swa_cache;
  wp.kv_stride_batch = 512;
  wp.batch_size = rows;
  wp.eps = 1e-6f;
  wp.input_is_fp32 = true;
  wp.weight_is_fp32 = false;
  compressed_kv_kernel<<<3 * rows, 256, 0, st>>>(
      (const float*)b->main_state,
      (const float*)b->main_ape,
      (const C128PlanD*)b->plan,
      (const float*)b->main_norm,
      (const float*)b->freqs,
      (const int64_t*)b->dst,
      static_cast<float2*>(b->scratch),
      static_cast<unsigned int*>(b->done),
      (uint8_t*)b->main_cache,
      wp);
  return int(cudaGetLastError());
}

}  // namespace sail_c128
