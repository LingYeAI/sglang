#pragma once
#include <deep_gemm/impls/v41f_wv_o_tile.cuh>

namespace wo_projection {

namespace proj = deep_gemm::v41f_projection;
namespace eq = deep_gemm::epilogue::quant;

// Warp 3 overlaps warp 2 on columns 80-95 and stores only columns 96-111.
template <int Stages, bool Prefetch = true, bool SplitAiu = true, bool SkipPrefWait = false>
struct Tile112 {
  static constexpr int BM = 16, BN = 112, BK = 128, ThreadNum = 128;
  static constexpr int PrefillStages = Stages - 1;
  static constexpr int BOffset = Prefetch ? BM * BK : BM * BK * Stages;
  static constexpr int AStageBytes = Prefetch ? (BM + BN) * BK : BM * BK;
  static constexpr int BStageBytes = Prefetch ? (BM + BN) * BK : BN * BK;
  using Fp8 = proj::ProjectionFp8;
  using Bf16 = proj::ProjectionBf16;
  using A = proj::ProjectionOperand<BM, AStageBytes, false>;
  using B = proj::ProjectionOperand<BN, BStageBytes, true>;
  using B2 = proj::ProjectionOperand<32, BStageBytes, true>;
  using WarpMma2 = cute::TiledMMA<
      cute::MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN>,
      cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>,
      cute::Tile<cute::_16, cute::_32, cute::_32>>;

  template <class Atom, int Rows, int StageBytes>
  CUTLASS_DEVICE static auto shared_tile(char* base) {
    using namespace cute;
    const auto layout = typename Atom::SmemAtom{};
    return make_tensor(
        make_smem_ptr(reinterpret_cast<Fp8*>(base)),
        make_layout(
            make_shape(Int<Rows>{}, Int<BK>{}, Int<Stages>{}),
            make_stride(stride<0>(layout), stride<1>(layout), Int<StageBytes>{})));
  }

  template <int KTotal = 8192>
  CUTLASS_DEVICE static void prefill_weights(const Fp8* __restrict__ b_col, char* smem) {
    using namespace cute;
    static_assert(Prefetch);
    const int warp = cutlass::canonical_warp_idx_sync();
    if (warp != 1) return;
    typename B::G2S copy_b;
    copy_b.desc_.template init<Fp8, false, BN, BK>(nullptr, BN, KTotal, make_stride(int64_t(KTotal), _1{}, int64_t(0)));
    const auto b =
        make_tensor(make_gmem_ptr(b_col), make_shape(Int<BN>{}, Int<KTotal>{}), make_stride(int64_t(KTotal), _1{}));
    const auto bt = local_tile(make_mix_tensor_like(b), make_shape(Int<BN>{}, Int<BK>{}), make_coord(0, _));
    const auto sl = copy_b.get_slice(threadIdx.x);
    const auto gB = sl.partition_S(bt);
    const auto sB = sl.partition_D(shared_tile<B, BN, BStageBytes>(smem + BOffset));
#pragma unroll
    for (int k = 0; k < PrefillStages; ++k) {
      copy(copy_b, gB(_, _, _, k), sB(_, _, _, k));
      cp_async_fence();
    }
  }

  template <int kRows, int KTotal = 8192, int NTotal = 4096>
  CUTLASS_DEVICE static void
  run(const Fp8* __restrict__ a_ptr,
      const float* __restrict__ sa_ptr,
      const Fp8* __restrict__ b_col,
      const float* __restrict__ sb_col,
      Bf16* __restrict__ out_col,
      char* smem,
      bool weights_prefetched) {
    using namespace cute;
    constexpr int KTiles = KTotal / BK;
    const int warp = cutlass::canonical_warp_idx_sync();
    const int lane = int(threadIdx.x) & 31;
    const int row_offset_b = (warp < 3) ? (warp * 32) : 80;

    typename A::G2S copy_a;
    typename B::G2S copy_b;
    copy_a.desc_.template init<Fp8, false, BM, BK>(
        nullptr, kRows, KTotal, make_stride(int64_t(KTotal), _1{}, int64_t(0)));
    copy_b.desc_.template init<Fp8, false, BN, BK>(nullptr, BN, KTotal, make_stride(int64_t(KTotal), _1{}, int64_t(0)));
    const auto ga =
        make_tensor(make_gmem_ptr(a_ptr), make_shape(kRows, Int<KTotal>{}), make_stride(int64_t(KTotal), _1{}));
    const auto gb =
        make_tensor(make_gmem_ptr(b_col), make_shape(Int<BN>{}, Int<KTotal>{}), make_stride(int64_t(KTotal), _1{}));
    const auto ga_t = local_tile(make_mix_tensor_like(ga), make_shape(Int<BM>{}, Int<BK>{}), make_coord(0, _));
    const auto gb_t = local_tile(make_mix_tensor_like(gb), make_shape(Int<BN>{}, Int<BK>{}), make_coord(0, _));
    const auto sa_s = copy_a.get_slice(threadIdx.x);
    const auto sb_s = copy_b.get_slice(threadIdx.x);
    const auto gA = sa_s.partition_S(ga_t);
    const auto gB = sb_s.partition_S(gb_t);
    const auto sA_d = sa_s.partition_D(shared_tile<A, BM, AStageBytes>(smem));
    const auto sB_d = sb_s.partition_D(shared_tile<B, BN, BStageBytes>(smem + BOffset));

    if constexpr (Prefetch) {
      if (weights_prefetched) {
        if constexpr (!SkipPrefWait) cp_async_wait<0>();
      } else if (warp == 1) {
#pragma unroll
        for (int k = 0; k < PrefillStages; ++k) {
          copy(copy_b, gB(_, _, _, k), sB_d(_, _, _, k));
          cp_async_fence();
        }
      }
      if (warp == 0) {
#pragma unroll
        for (int k = 0; k < PrefillStages; ++k) {
          copy(copy_a, gA(_, _, _, k), sA_d(_, _, _, k));
          cp_async_fence();
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < Stages - 1; ++k) {
        if constexpr (SplitAiu) {
          if (warp == 0)
            copy(copy_a, gA(_, _, _, k), sA_d(_, _, _, k));
          else if (warp == 1)
            copy(copy_b, gB(_, _, _, k), sB_d(_, _, _, k));
        } else if (warp == 0) {
          copy(copy_a, gA(_, _, _, k), sA_d(_, _, _, k));
          copy(copy_b, gB(_, _, _, k), sB_d(_, _, _, k));
        }
        cp_async_fence();
      }
    }
    if constexpr (SplitAiu) {
      if (warp == 0)
        copy(copy_a, gA(_, _, _, Stages - 1), sA_d(_, _, _, Stages - 1));
      else if (warp == 1)
        copy(copy_b, gB(_, _, _, Stages - 1), sB_d(_, _, _, Stages - 1));
    } else if (warp == 0) {
      copy(copy_a, gA(_, _, _, Stages - 1), sA_d(_, _, _, Stages - 1));
      copy(copy_b, gB(_, _, _, Stages - 1), sB_d(_, _, _, Stages - 1));
    }
    cp_async_fence();

    constexpr int sc_stage = KTiles % Stages;
    auto load_scales = [&]() {
      using CopyScale = PPU_CP_ASYNC_CACHEGLOBAL<float>;
      float* sa_s_p = reinterpret_cast<float*>(smem + sc_stage * AStageBytes);
      float* sb_s_p = reinterpret_cast<float*>(smem + BOffset + sc_stage * BStageBytes);
#pragma unroll
      for (int i = int(threadIdx.x); i < BM; i += ThreadNum)
        if (i < kRows) CopyScale::copy(sa_ptr[i], sa_s_p[i]);
#pragma unroll
      for (int i = int(threadIdx.x); i < BN; i += ThreadNum)
        CopyScale::copy(sb_col[i], sb_s_p[i]);
    };

    const auto shared_a = shared_tile<A, BM, AStageBytes>(smem);
    const auto shared_b = shared_tile<B2, 32, BStageBytes>(smem + BOffset + row_offset_b * BK);
    const WarpMma2 mma;
    const auto thread_mma = mma.get_thread_slice(lane);
    auto regs_a = thread_mma.partition_fragment_A(shared_a(_, _, 0));
    auto regs_b = thread_mma.partition_fragment_B(shared_b(_, _, 0));
    auto accum = partition_fragment_C(mma, make_shape(Int<BM>{}, Int<32>{}));
    clear(accum);
    const auto s2r_a = make_tiled_copy_A(typename A::S2R{}, mma);
    const auto s2r_b = make_tiled_copy_B(typename B2::S2R{}, mma);
    const auto sl_a = s2r_a.get_thread_slice(Int<0>{});
    const auto sl_b = s2r_b.get_thread_slice(Int<0>{});
    const auto src_a = sl_a.partition_S(make_mix_tensor_like(shared_a));
    const auto src_b = sl_b.partition_S(make_mix_tensor_like(shared_b));
    auto dst_a = sl_a.retile_D(regs_a);
    auto dst_b = sl_b.retile_D(regs_b);
    constexpr int Steps = decltype(size<2>(dst_a))::value;
    constexpr int MmasPerStep = decltype(size<2>(regs_a))::value / Steps;

    cp_async_wait<Stages - 1>();
    __syncthreads();
    copy(s2r_a, src_a(_, _, Int<0>{}, 0), dst_a(_, _, Int<0>{}));
    copy(s2r_b, src_b(_, _, Int<0>{}, 0), dst_b(_, _, Int<0>{}));

    int stage = 0;
#pragma unroll 1
    for (int k = 0; k < KTiles; ++k) {
      for_each(make_int_sequence<Steps>{}, [&](auto step) {
        constexpr int NextStep = (decltype(step)::value + 1) % Steps;
        copy(s2r_a, src_a(_, _, Int<NextStep>{}, stage), dst_a(_, _, Int<NextStep>{}));
        copy(s2r_b, src_b(_, _, Int<NextStep>{}, stage), dst_b(_, _, Int<NextStep>{}));
#pragma unroll
        for (int i = 0; i < MmasPerStep; ++i) {
          const int atom = step * MmasPerStep + i;
          gemm(mma, accum, regs_a(_, _, atom), regs_b(_, _, atom), accum);
        }
        if constexpr (decltype(step)::value == Steps - 2) {
          cp_async_wait<Stages - 2>();
          __syncthreads();
          if (k + Stages < KTiles) {
            if constexpr (SplitAiu) {
              if (warp == 0)
                copy(copy_a, gA(_, _, _, k + Stages), sA_d(_, _, _, stage));
              else if (warp == 1)
                copy(copy_b, gB(_, _, _, k + Stages), sB_d(_, _, _, stage));
            } else if (warp == 0) {
              copy(copy_a, gA(_, _, _, k + Stages), sA_d(_, _, _, stage));
              copy(copy_b, gB(_, _, _, k + Stages), sB_d(_, _, _, stage));
            }
          } else if (k + Stages == KTiles)
            load_scales();
          cp_async_fence();
          stage = stage + 1 == Stages ? 0 : stage + 1;
        }
      });
    }
    cp_async_wait<0>();
    __syncthreads();

    const float* sa_s_p = reinterpret_cast<const float*>(smem + sc_stage * AStageBytes);
    const float* sb_s_p = reinterpret_cast<const float*>(smem + BOffset + sc_stage * BStageBytes);
    const auto coords = thread_mma.partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<32>{})));
#pragma unroll
    for (int wm = 0; wm < decltype(size<1>(coords))::value; ++wm) {
#pragma unroll
      for (int mm = 0; mm < decltype(size<1>(shape<0>(coords)))::value; ++mm) {
        const int row = get<0>(coords(make_coord(0, mm, 0), wm, 0));
        if (row >= kRows) continue;
        const float rscale = sa_s_p[row];
#pragma unroll
        for (int wn = 0; wn < decltype(size<2>(coords))::value; ++wn) {
#pragma unroll
          for (int nn = 0; nn < decltype(size<2>(shape<0>(coords)))::value; ++nn) {
            const auto p0 = make_coord(0, mm, nn);
            const auto p1 = make_coord(1, mm, nn);
            const int col = get<1>(coords(p0, wm, wn));
            if (warp == 3 && col < 16) continue;
            const int gcol = row_offset_b + col;
            const float lo = accum(p0, wm, wn) * rscale * sb_s_p[gcol];
            const float hi = accum(p1, wm, wn) * rscale * sb_s_p[gcol + 1];
            *reinterpret_cast<uint32_t*>(out_col + int64_t(row) * NTotal + gcol) = eq::bf16_pair(lo, hi);
          }
        }
      }
    }
  }
};

}  // namespace wo_projection
