#include <deep_gemm/impls/v41f_wv_o_tile.cuh>

#include "projection_tile.cuh"
#include <cooperative_groups.h>
namespace sail_wo {
constexpr int StagesA = 5, StagesB = 8;
constexpr bool PrefWa = true, PrefWb = true;

namespace proj = deep_gemm::v41f_projection;
namespace eq = deep_gemm::epilogue::quant;
namespace cg = cooperative_groups;

constexpr float kInvFp8E4M3Max = 1.0f / 448.0f;

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(b), "f"(a));
  return packed;
}

__device__ __forceinline__ uint32_t bf16x2_abs_bits(uint32_t w) {
  return w & 0x7fff7fffu;
}
__device__ __forceinline__ float bf16_bits_to_f32(uint32_t b) {
  return __uint_as_float((b & 0xffffu) << 16);
}

__device__ __forceinline__ uint32_t inv_rope_pair(uint32_t bf2_bits, float f_real, float f_imag) {
  const __nv_bfloat162 d = *reinterpret_cast<const __nv_bfloat162*>(&bf2_bits);
  const float2 xf = __bfloat1622float2(d);
  const float2 out = {
      xf.x * f_real + xf.y * f_imag,
      xf.y * f_real - xf.x * f_imag,
  };
  const __nv_bfloat162 ob = __float22bfloat162_rn(out);
  return *reinterpret_cast<const uint32_t*>(&ob);
}

__device__ __forceinline__ void phase1_inv_rope_quant_a_ni(
    int row,
    __nv_bfloat16* __restrict__ x,
    const int64_t* __restrict__ pos,
    const float* __restrict__ freq,
    uint8_t* __restrict__ aq,
    float* __restrict__ as,
    char* smem) {
  const int tok = row >> 3;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t p = pos[tok];
  const float* __restrict__ fptr = freq + p * 64;

  __nv_bfloat16* __restrict__ row_ptr = x + static_cast<int64_t>(row) * 4096;
  uint4* h0_u4 = reinterpret_cast<uint4*>(row_ptr + (warp * 2 + 0) * 512);
  uint4* h1_u4 = reinterpret_cast<uint4*>(row_ptr + (warp * 2 + 1) * 512);

  const uint4 a0 = h0_u4[lane];
  uint4 a1 = h0_u4[32 + lane];
  const uint4 b0 = h1_u4[lane];
  uint4 b1 = h1_u4[32 + lane];

  if (lane >= 24) {
    const int pair_base = (lane - 24) * 4;
    const float4 f01 = *reinterpret_cast<const float4*>(fptr + pair_base * 2);
    const float4 f23 = *reinterpret_cast<const float4*>(fptr + (pair_base + 2) * 2);
    a1.x = inv_rope_pair(a1.x, f01.x, f01.y);
    a1.y = inv_rope_pair(a1.y, f01.z, f01.w);
    a1.z = inv_rope_pair(a1.z, f23.x, f23.y);
    a1.w = inv_rope_pair(a1.w, f23.z, f23.w);
    b1.x = inv_rope_pair(b1.x, f01.x, f01.y);
    b1.y = inv_rope_pair(b1.y, f01.z, f01.w);
    b1.z = inv_rope_pair(b1.z, f23.x, f23.y);
    b1.w = inv_rope_pair(b1.w, f23.z, f23.w);
  }

  uint32_t pm = 0u;
  pm = __vmaxu2(pm, bf16x2_abs_bits(a0.x));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a0.y));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a0.z));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a0.w));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a1.x));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a1.y));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a1.z));
  pm = __vmaxu2(pm, bf16x2_abs_bits(a1.w));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b0.x));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b0.y));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b0.z));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b0.w));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b1.x));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b1.y));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b1.z));
  pm = __vmaxu2(pm, bf16x2_abs_bits(b1.w));

  const uint32_t max_bits = max(pm & 0x7fffu, pm >> 16);
  float local_max;
  if (max_bits <= 0x7f80u) {
    local_max = bf16_bits_to_f32(max_bits);
  } else {
    local_max = 0.0f;
    const uint32_t ws[16] = {
        a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      local_max = fmaxf(local_max, fabsf(bf16_bits_to_f32(ws[i])));
      local_max = fmaxf(local_max, fabsf(bf16_bits_to_f32(ws[i] >> 16)));
    }
  }

  float wmax = warp_reduce_max(local_max);
  float* smem_max = reinterpret_cast<float*>(smem);
  if (lane == 0) smem_max[warp] = wmax;
  __syncthreads();

  if (warp == 0 && lane == 0) {
    float bmax = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
    const float scale = bmax * kInvFp8E4M3Max;
    as[row] = scale;
    smem_max[4] = (scale == 0.0f) ? 0.0f : (1.0f / scale);
  }
  __syncthreads();

  const float scale_inv = smem_max[4];
  auto quant_u4 = [&](const uint4& v) -> uint2 {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const uint16_t p0 = pack_e4m3x2_f32(f0.x * scale_inv, f0.y * scale_inv);
    const uint16_t p1 = pack_e4m3x2_f32(f1.x * scale_inv, f1.y * scale_inv);
    const uint16_t p2 = pack_e4m3x2_f32(f2.x * scale_inv, f2.y * scale_inv);
    const uint16_t p3 = pack_e4m3x2_f32(f3.x * scale_inv, f3.y * scale_inv);
    return make_uint2(uint32_t(p0) | (uint32_t(p1) << 16), uint32_t(p2) | (uint32_t(p3) << 16));
  };

  uint2* q0_u2 = reinterpret_cast<uint2*>(aq + static_cast<int64_t>(row) * 4096 + (warp * 2 + 0) * 512);
  uint2* q1_u2 = reinterpret_cast<uint2*>(aq + static_cast<int64_t>(row) * 4096 + (warp * 2 + 1) * 512);
  q0_u2[lane] = quant_u4(a0);
  q0_u2[32 + lane] = quant_u4(a1);
  q1_u2[lane] = quant_u4(b0);
  q1_u2[32 + lane] = quant_u4(b1);
}
template <int kRows, int StagesB, bool PrefWb>
__device__ __forceinline__ void phase4_wob_ni(
    int cta,
    const uint8_t* __restrict__ bq,
    const float* __restrict__ bs,
    const cutlass::float_e4m3_t* __restrict__ wb,
    const float* __restrict__ sb,
    cutlass::bfloat16_t* __restrict__ z,
    char* smem,
    bool prefetched) {
  const int tid = int(threadIdx.x);
  // Split 4096 columns across 39 CTAs using 22 tiles of width 112 and 17 of width 96.
  if (cta >= 39) return;
  const int b5_idx = (cta * 17) % 39;
  if (b5_idx < 22) {
    const int col = b5_idx * 112;
    wo_projection::Tile112<StagesB, PrefWb, true, true>::template run<kRows>(
        reinterpret_cast<const cutlass::float_e4m3_t*>(bq),
        bs,
        wb + int64_t(col) * 8192,
        sb + col,
        z + col,
        smem,
        prefetched);
  } else {
    using ConfigB = proj::ProjectionTile<16, 96, 128, 16, 32, 8, PrefWb, false, true>;
    using PipeB = proj::ProjectionPipeline<ConfigB, 8192, 96, 8192, 4096, 1>;
    if (tid >= ConfigB::ThreadNum) return;
    const int col = 22 * 112 + (b5_idx - 22) * 96;
    const typename PipeB::Tile tileB{
        reinterpret_cast<const cutlass::float_e4m3_t*>(bq), wb + int64_t(col) * 8192, bs, sb + col, z + col, 0, 0};
    PipeB pipeB(kRows, smem);
    const auto opsB = pipeB.operands(tileB, kRows);
    if constexpr (PrefWb) {
      if (prefetched) {
      } else {
        pipeB.template prefill_o_operand<true>(opsB);
      }
      pipeB.template prefill_o_operand<false>(opsB);
    }
    const auto accumB = pipeB.multiply(opsB, tileB, kRows, 0);
    cute::cp_async_wait<0>();
    ConfigB::barrier();
    pipeB.store(accumB, tileB, kRows, PipeB::scale_stage(0));
  }
}

template <int kRows, int StagesA>
__device__ __forceinline__ void prefill_wa_ni(
    int g,
    int nt,
    const uint8_t* __restrict__ aq,
    const cutlass::float_e4m3_t* __restrict__ wa,
    const float* __restrict__ as,
    const float* __restrict__ sa,
    char* smem) {
  using ConfigA = proj::ProjectionTile<16, 128, 128, 16, 32, StagesA, true>;
  using PipeA = proj::ProjectionPipeline<ConfigA, 4096, 1024, 32768, 8192, 8>;
  const typename PipeA::Tile tileA{
      reinterpret_cast<const cutlass::float_e4m3_t*>(aq) + g * 4096,
      wa + int64_t(g) * 1024 * 4096,
      as + g,
      sa + g * 1024,
      nullptr,
      0,
      nt * 128};
  PipeA pipeA(kRows, smem);
  const auto opsA = pipeA.operands(tileA, kRows);
  pipeA.template prefill_o_operand<true>(opsA);
}

template <int kRows, int StagesB>
__device__ __forceinline__ bool prefill_wb_ni(
    int cta,
    const uint8_t* __restrict__ bq,
    const cutlass::float_e4m3_t* __restrict__ wb,
    const float* __restrict__ bs,
    const float* __restrict__ sb,
    char* smem) {
  if (cta >= 39) return false;
  const int b5_idx = (cta * 17) % 39;
  if (b5_idx < 22) {
    const int col = b5_idx * 112;
    wo_projection::Tile112<StagesB, true, true, true>::prefill_weights(wb + int64_t(col) * 8192, smem);
  } else {
    using ConfigB = proj::ProjectionTile<16, 96, 128, 16, 32, 8, true, false, true>;
    using PipeB = proj::ProjectionPipeline<ConfigB, 8192, 96, 8192, 4096, 1>;
    if (int(threadIdx.x) < ConfigB::ThreadNum) {
      const int col = 22 * 112 + (b5_idx - 22) * 96;
      const typename PipeB::Tile tileB{
          reinterpret_cast<const cutlass::float_e4m3_t*>(bq), wb + int64_t(col) * 8192, bs, sb + col, nullptr, 0, 0};
      PipeB pipeB(kRows, smem);
      const auto opsB = pipeB.operands(tileB, kRows);
      pipeB.template prefill_o_operand<true>(opsB);
    }
  }
  return true;
}
template <int kRows, bool Padded = false>
__global__ __launch_bounds__(128, 10) void fused_output_projection(
    __nv_bfloat16* __restrict__ x,
    const int64_t* __restrict__ pos,
    const float* __restrict__ freq,
    uint8_t* __restrict__ aq,
    float* __restrict__ as,
    const cutlass::float_e4m3_t* __restrict__ wa,
    const float* __restrict__ sa,
    uint8_t* __restrict__ bq,
    float* __restrict__ bs,
    const cutlass::float_e4m3_t* __restrict__ wb,
    const float* __restrict__ sb,
    cutlass::bfloat16_t* __restrict__ z,
    uint8_t* __restrict__ scratch,
    int rows) {
  extern __shared__ char smem[];
  const int cta = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const auto grid = cg::this_grid();
  uint16_t* partial_max = reinterpret_cast<uint16_t*>(scratch);

  const int g = cta & 7;
  const int nt = cta >> 3;
  const int producer = g * 8 + nt;

  prefill_wa_ni<kRows, StagesA>(g, nt, aq, wa, as, sa, smem);
  // Keep all 64 column tiles resident, even when only a few have input rows.
  if (!Padded || cta < rows * 8) {
    phase1_inv_rope_quant_a_ni(cta, x, pos, freq, aq, as, smem);
  } else {
    // The projection pipelines are faster with at least eight matrix rows.
    // Fill the padded groups here so they never read positions or stale data.
    uint4* dst = reinterpret_cast<uint4*>(aq + cta * 4096);
    dst[tid] = dst[tid + 128] = make_uint4(0, 0, 0, 0);
    if (tid == 0) as[cta] = 0.0f;
  }
  if constexpr (kRows == 16) {
    // All warps must finish reading the first scale before reusing smem.
    __syncthreads();
    phase1_inv_rope_quant_a_ni(cta + 64, x, pos, freq, aq, as, smem);
  }
  grid.sync();
  bool wb_prefetched = false;
  using ConfigA = proj::ProjectionTile<16, 128, 128, 16, 32, StagesA, PrefWa>;
  using PipeA = proj::ProjectionPipeline<ConfigA, 4096, 1024, 32768, 8192, 8>;

  using MmaA = typename ConfigA::Mma;
  const auto coords = MmaA{}.get_thread_slice(tid).partition_C(
      cute::make_identity_tensor(cute::make_shape(cute::Int<16>{}, cute::Int<128>{})));
  constexpr int outer_m = decltype(cute::size<1>(coords))::value;
  constexpr int inner_m = decltype(cute::size<1>(cute::shape<0>(coords)))::value;
  constexpr int outer_n = decltype(cute::size<2>(coords))::value;
  constexpr int inner_n = decltype(cute::size<2>(cute::shape<0>(coords)))::value;
  uint32_t pairs[outer_m][inner_m][outer_n][inner_n];

  {
    const typename PipeA::Tile tileA{
        reinterpret_cast<const cutlass::float_e4m3_t*>(aq) + g * 4096,
        wa + int64_t(g) * 1024 * 4096,
        as + g,
        sa + g * 1024,
        nullptr,
        0,
        nt * 128};
    PipeA pipeA(kRows, smem);
    const auto opsA = pipeA.operands(tileA, kRows);
    if constexpr (PrefWa) {
      pipeA.template prefill_o_operand<false>(opsA);
    }
    const auto accum = pipeA.multiply(opsA, tileA, kRows, 0);
    cute::cp_async_wait<0>();
    ConfigA::barrier();

    constexpr int sstage = PipeA::scale_stage(0);
    const float* sa_smem = reinterpret_cast<const float*>(smem + sstage * ConfigA::AStageBytes);
    const float* sb_smem = reinterpret_cast<const float*>(smem + ConfigA::BOffset + sstage * ConfigA::BStageBytes);

    float lane_max[outer_m][inner_m];
#pragma unroll
    for (int wm = 0; wm < outer_m; ++wm) {
#pragma unroll
      for (int mm = 0; mm < inner_m; ++mm) {
        const int row = cute::get<0>(coords(cute::make_coord(0, mm, 0), wm, 0));
        uint32_t pm = 0u;
        float row_scale = (row < kRows) ? sa_smem[row] : 0.0f;
#pragma unroll
        for (int wn = 0; wn < outer_n; ++wn) {
#pragma unroll
          for (int nn = 0; nn < inner_n; ++nn) {
            const auto p0 = cute::make_coord(0, mm, nn);
            const auto p1 = cute::make_coord(1, mm, nn);
            const int col = cute::get<1>(coords(p0, wm, wn));
            const float lo = accum(p0, wm, wn) * row_scale * sb_smem[col];
            const float hi = accum(p1, wm, wn) * row_scale * sb_smem[col + 1];
            const uint32_t bits = eq::bf16_pair(lo, hi);
            pairs[wm][mm][wn][nn] = bits;
            pm = __vmaxu2(pm, bits & 0x7fff7fffu);
          }
        }
        const uint32_t top = max(pm & 0xffffu, pm >> 16);
        float maximum;
        if (top <= 0x7f80u) {
          maximum = __uint_as_float(top << 16);
        } else {
          maximum = 0.0f;
#pragma unroll
          for (int wn = 0; wn < outer_n; ++wn) {
#pragma unroll
            for (int nn = 0; nn < inner_n; ++nn) {
              const uint32_t bits = pairs[wm][mm][wn][nn];
              maximum = fmaxf(maximum, fabsf(__uint_as_float(bits << 16)));
              maximum = fmaxf(maximum, fabsf(__uint_as_float(bits & 0xffff0000u)));
            }
          }
        }
        lane_max[wm][mm] = eq::warp_amax<4>(maximum);
      }
    }
    ConfigA::barrier();
    float* maxima = reinterpret_cast<float*>(smem);
    if ((tid & 3) == 0) {
#pragma unroll
      for (int wm = 0; wm < outer_m; ++wm) {
#pragma unroll
        for (int mm = 0; mm < inner_m; ++mm) {
          const int row = cute::get<0>(coords(cute::make_coord(0, mm, 0), wm, 0));
          if (row < kRows) maxima[warp * kRows + row] = lane_max[wm][mm];
        }
      }
    }
    ConfigA::barrier();
    if (tid < kRows) {
      float top =
          fmaxf(fmaxf(maxima[tid], maxima[kRows + tid]), fmaxf(maxima[2 * kRows + tid], maxima[3 * kRows + tid]));
      partial_max[tid * 64 + producer] = static_cast<uint16_t>(__float_as_uint(top) >> 16);
    }
  }
  grid.sync();

  {
    if constexpr (PrefWb) {
      wb_prefetched = prefill_wb_ni<kRows, StagesB>(cta, bq, wb, bs, sb, smem);
    }
    float* shared_inv = reinterpret_cast<float*>(smem);
    constexpr int rows_per_warp = kRows / 4;
    {
      const int lane = tid & 31;
#pragma unroll
      for (int r_iter = 0; r_iter < rows_per_warp; ++r_iter) {
        const int row = warp * rows_per_warp + r_iter;
        const uint32_t v = *reinterpret_cast<const uint32_t*>(partial_max + row * 64 + lane * 2);
        uint32_t wpm = max(v & 0x7fffu, (v >> 16) & 0x7fffu);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          wpm = max(wpm, __shfl_xor_sync(0xffffffffu, wpm, off));
        }
        if (lane == 0) {
          const float amax = __uint_as_float(wpm << 16);
          const float scale = amax * kInvFp8E4M3Max;
          if (producer == 0) bs[row] = scale;
          shared_inv[row] = (scale == 0.0f) ? 0.0f : (1.0f / scale);
        }
      }
    }
    __syncthreads();

    uint8_t* out_base = bq + producer * 128;
#pragma unroll
    for (int wm = 0; wm < outer_m; ++wm) {
#pragma unroll
      for (int mm = 0; mm < inner_m; ++mm) {
        const int row = cute::get<0>(coords(cute::make_coord(0, mm, 0), wm, 0));
        if (row >= kRows) continue;
        const float inv = shared_inv[row];
#pragma unroll
        for (int wn = 0; wn < outer_n; ++wn) {
#pragma unroll
          for (int nn = 0; nn < inner_n; ++nn) {
            const int col = cute::get<1>(coords(cute::make_coord(0, mm, nn), wm, wn));
            const uint32_t bits = pairs[wm][mm][wn][nn];
            const float lo = __uint_as_float(bits << 16) * inv;
            const float hi = __uint_as_float(bits & 0xffff0000u) * inv;
            *reinterpret_cast<uint16_t*>(out_base + int64_t(row) * 8192 + col) = pack_e4m3x2_f32(lo, hi);
          }
        }
      }
    }
  }
  grid.sync();

  phase4_wob_ni<kRows, StagesB, PrefWb>(cta, bq, bs, wb, sb, z, smem, wb_prefetched);
}

}  // namespace sail_wo

constexpr int kSmem = 131072;
static auto projection_kernel(int rows) -> decltype(&sail_wo::fused_output_projection<8>) {
  using sail_wo::fused_output_projection;
  switch (rows) {
    case 1:
    case 2:
    case 4:
      return fused_output_projection<8, true>;
    case 8:
      return fused_output_projection<8>;
    case 16:
      return fused_output_projection<16>;
    default:
      return nullptr;
  }
}

extern "C" int wo_init(int rows) {
  auto fn = projection_kernel(rows);
  if (!fn) return int(cudaErrorInvalidValue);
  auto status = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (status != cudaSuccess) return int(status);
  int blocks = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, kSmem);
  if (status != cudaSuccess) return int(status);
  // Insufficient residency disables only this shape.
  return blocks >= 2 ? 0 : -1;
}

extern "C" int wo_launch(void** buffers, cudaStream_t stream, int rows) {
  auto fn = projection_kernel(rows);
  if (!fn) return int(cudaErrorInvalidValue);
  void* args[14];
  args[13] = &rows;
  for (int i = 0; i < 13; ++i)
    args[i] = &buffers[i];
  return int(cudaLaunchCooperativeKernel((void*)fn, dim3(64), dim3(128), args, kSmem, stream));
}
