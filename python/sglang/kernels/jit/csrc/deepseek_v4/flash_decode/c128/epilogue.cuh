#pragma once
#include "../projection/epilogue.cuh"

namespace sail_c128 {

using namespace cute;

// C128 projection layout:
// [0, 1024)    Q-A (fp8 -> bf16 in ptr_D for query normalization and quantization)
// [1024, 1536) SWA Win (fp8 -> fp32 in win_y2)
// [1536, 2560) MainComp (bf16 -> fp32 directly into state[write_loc])
struct C128Layout {
  static constexpr int kWinBegin = 1024;
  static constexpr int kWinWidth = 512;
  static constexpr int kMainBegin = 1536;
  static constexpr int kMainWidth = 1024;
};

enum C128Fam { C128_FAM_Y = 0, C128_FAM_WIN = 1, C128_FAM_MAIN = 2 };

template <
    class StrideC_,
    class StrideD_,
    class ThreadEpilogueOp_,
    class EpilogueSchedule_,
    bool IsAlignedN = true,
    int kEmitMode = 4>
class C128Epilogue {
 public:
  using Layout = C128Layout;
  static constexpr int kWinBegin = Layout::kWinBegin;
  static constexpr int kWinWidth = Layout::kWinWidth;
  static constexpr int kMainBegin = Layout::kMainBegin;
  static constexpr int kMainWidth = Layout::kMainWidth;

  using EpilogueSchedule = EpilogueSchedule_;
  using DispatchPolicy = EpilogueSchedule_;
  using ThreadEpilogueOp = ThreadEpilogueOp_;
  using ElementOutput = typename ThreadEpilogueOp::ElementOutput;
  using FragmentAccumulator = typename ThreadEpilogueOp::FragmentAccumulator;
  using ElementAccumulator = typename ThreadEpilogueOp::ElementAccumulator;
  using ElementCompute = typename ThreadEpilogueOp::ElementCompute;
  using ElementScalar = ElementCompute;
  using ElementC = typename ThreadEpilogueOp::ElementC;
  using StrideC = StrideC_;
  using ElementD = typename ThreadEpilogueOp::ElementD;
  using StrideD = StrideD_;

  using GmemTiledCopyC = void;
  using GmemTiledCopyD = void;

  static const bool kIsAlignedN = IsAlignedN;
  static const int kOutputAlignment = ThreadEpilogueOp::kCount;
  using AlignmentType = typename cute::uint_bit<sizeof_bits<ElementOutput>::value * kOutputAlignment>::type;
  using VectorType = cutlass::Array<ElementD, kOutputAlignment>;
  using CopyAtomR2G = Copy_Atom<DefaultCopy, VectorType>;
  static_assert(kOutputAlignment == 2, "Alignment for epilogueOp should be 2");

  struct SharedStorage {};
  using TensorStorage = SharedStorage;

  struct Arguments {
    typename ThreadEpilogueOp::Params thread{};
    ElementC const* ptr_C = nullptr;
    StrideC dC{};
    ElementD* ptr_D = nullptr;
    StrideD dD{};
    flash_projection::ProjectionOutputs emit{};
  };
  using Params = Arguments;

  CUTLASS_HOST_DEVICE
  C128Epilogue(Params const& params_, SharedStorage const& = SharedStorage())
      : params(params_), epilogue_op(params_.thread) {}

  template <
      class ProblemShapeMNKL,
      class BlockShapeMNK,
      class BlockCoordMNKL,
      class FrgEngine,
      class FrgLayout,
      class TiledMma,
      class ResidueMNK>
  CUTLASS_HOST_DEVICE void operator()(
      ProblemShapeMNKL problem_shape_mnkl,
      BlockShapeMNK blk_shape_MNK,
      BlockCoordMNKL blk_coord_mnkl,
      cute::Tensor<FrgEngine, FrgLayout> const& accumulators,
      TiledMma tiled_mma,
      ResidueMNK residue_mnk,
      int thread_idx,
      [[maybe_unused]] char* smem_buf) {
    using namespace cute;
    using X = Underscore;

    auto M = get<0>(problem_shape_mnkl);
    auto N = get<1>(problem_shape_mnkl);
    auto L = get<3>(problem_shape_mnkl);

    auto stride_d = cutlass::epilogue::collective::detail::get_epilogue_stride<EpilogueSchedule>(params.dD);
    Tensor mD_mnl = make_tensor(make_gmem_ptr(params.ptr_D), make_shape(M, N, L), stride_d);
    Tensor gD_mnl = local_tile(mD_mnl, blk_shape_MNK, make_coord(_, _, _), Step<_1, _1, X>{});

    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord_mnkl;
    Tensor gD = gD_mnl(_, _, m_coord, n_coord, l_coord);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCgD = thr_mma.partition_C(gD);

    auto cD = make_identity_tensor(make_shape(unwrap(shape<0>(gD)), unwrap(shape<1>(gD))));
    Tensor tCcD = thr_mma.partition_C(cD);

    if constexpr (kEmitMode != 0) {
      const int m_base = m_coord * size<0>(blk_shape_MNK);
      const int n_base = n_coord * size<1>(blk_shape_MNK);
      int fam = C128_FAM_Y;
      if (n_base >= kMainBegin)
        fam = C128_FAM_MAIN;
      else if (n_base >= kWinBegin)
        fam = C128_FAM_WIN;

      if (fam != C128_FAM_Y) {
        const int res_m = get<0>(residue_mnk);
        const int res_n = get<1>(residue_mnk);
        const bool is_state = (fam == C128_FAM_MAIN);
        const int seg_begin = is_state ? kMainBegin : kWinBegin;

        CUTLASS_PRAGMA_UNROLL
        for (int warp_m = 0; warp_m < size<1>(tCgD); ++warp_m) {
          CUTLASS_PRAGMA_UNROLL
          for (int mma_m = 0; mma_m < size<1>(shape<0>(tCgD)); ++mma_m) {
            const int mi = get<0>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}));
            if (mi >= res_m) continue;
            const int row = m_base + mi;

            float* __restrict__ dst_row = nullptr;
            if (is_state) {
              const int e_row = params.emit.main_state_row[row];
              if (e_row < 0) continue;
              dst_row = params.emit.main_state + (size_t)e_row * kMainWidth;
            } else {
              dst_row = params.emit.win_y2 + (size_t)row * kWinWidth;
            }

            CUTLASS_PRAGMA_UNROLL
            for (int warp_n = 0; warp_n < size<2>(tCgD); ++warp_n) {
              CUTLASS_PRAGMA_UNROLL
              for (int mma_n = 0; mma_n < size<2>(shape<0>(tCgD)); ++mma_n) {
                const int ni = get<1>(tCcD(make_coord(Int<0>{}, mma_m, mma_n), warp_m, warp_n));
                if (ni >= res_n) continue;
                auto frg = accumulators(make_coord(_, mma_m, mma_n), warp_m, warp_n);
                float2 v = make_float2(frg(0), frg(1));
                const int seg = n_base + ni - seg_begin;
                if (!is_state) {
                  // Match BF16 QKV_A output for SWA Win
                  v.x = __bfloat162float(__float2bfloat16_rn(v.x));
                  v.y = __bfloat162float(__float2bfloat16_rn(v.y));
                }
                *reinterpret_cast<float2*>(dst_row + seg) = v;
              }
            }
          }
        }
        return;
      }
    }

    CUTLASS_PRAGMA_UNROLL
    for (int warp_m = 0; warp_m < size<1>(tCgD); ++warp_m) {
      CUTLASS_PRAGMA_UNROLL
      for (int mma_m = 0; mma_m < size<1>(shape<0>(tCgD)); ++mma_m) {
        auto condition = elem_less(
            tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}),
            make_coord(get<0>(residue_mnk), get<1>(residue_mnk)));
        if (condition) {
          CUTLASS_PRAGMA_UNROLL
          for (int warp_n = 0; warp_n < size<2>(tCgD); ++warp_n) {
            CUTLASS_PRAGMA_UNROLL
            for (int mma_n = 0; mma_n < size<2>(shape<0>(tCgD)); ++mma_n) {
              FragmentAccumulator input_array = *reinterpret_cast<const FragmentAccumulator*>(
                  accumulators(make_coord(_, mma_m, mma_n), warp_m, warp_n).data());
              auto output_array = epilogue_op(input_array);
              auto src_tensor = make_tensor(reinterpret_cast<VectorType*>(output_array.data()), make_shape(1));
              auto dst_tensor = make_tensor(
                  reinterpret_cast<VectorType*>(tCgD(make_coord(_, mma_m, mma_n), warp_m, warp_n).data().get()),
                  make_shape(1));
              copy(CopyAtomR2G{}, src_tensor, dst_tensor);
            }
          }
        }
      }
    }
  }

 private:
  Params params;
  ThreadEpilogueOp epilogue_op;
};

}  // namespace sail_c128
