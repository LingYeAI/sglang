// Projection stores adapted from the CUTLASS default epilogue.
#pragma once

namespace flash_projection {

using namespace cute;

struct ProjectionOutputs {
  float* main_state = nullptr;  // [rows, 2048] fp32
  const int* main_state_row = nullptr;
  float* idx_state = nullptr;  // [rows, 512] fp32
  const int* idx_state_row = nullptr;
  float* win_y2 = nullptr;  // [M, 512] fp32
  float* w64 = nullptr;
  float w64_scale = 1.0f;
};

enum OutputKind { FAM_Y = 0, FAM_WIN, FAM_MAIN, FAM_IDX, FAM_W64 };
template <int QLoraRank = 1536>
struct ProjectionLayout {
  static_assert(QLoraRank == 1024 || QLoraRank == 1536, "Projection supports Flash Q1024 and Pro Q1536");
  static constexpr int kWinBegin = QLoraRank;
  static constexpr int kWinWidth = 512;
  static constexpr int kMainBegin = kWinBegin + kWinWidth;
  static constexpr int kMainWidth = 2048;
  static constexpr int kIdxBegin = kMainBegin + kMainWidth;
  static constexpr int kIdxWidth = 512;
  static constexpr int kW64Begin = kIdxBegin + kIdxWidth;
  static constexpr int kW64Width = 64;
};

template <
    class StrideC_,
    class StrideD_,
    class ThreadEpilogueOp_,
    class EpilogueSchedule_,
    bool IsAlignedN = false,
    int kEmitMode = 0,
    int kNOffset = 0,
    int QLoraRank = 1536>
class ProjectionEpilogue {
 public:
  using Layout = ProjectionLayout<QLoraRank>;
  static constexpr int kWinBegin = Layout::kWinBegin;
  static constexpr int kMainBegin = Layout::kMainBegin;
  static constexpr int kIdxBegin = Layout::kIdxBegin;
  static constexpr int kW64Begin = Layout::kW64Begin;
  static constexpr int kMainWidth = Layout::kMainWidth;
  static constexpr int kIdxWidth = Layout::kIdxWidth;
  static constexpr int kWinWidth = Layout::kWinWidth;
  static constexpr int kW64Width = Layout::kW64Width;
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
  static_assert(kOutputAlignment == 2, "Alignment for epilogueOp should be 2 for notsm epilogue");

  static_assert(cute::rank(StrideC{}) == 3, "StrideCD must be rank-3: [M, N, L]");
  static_assert(cute::rank(StrideD{}) == 3, "StrideCD must be rank-3: [M, N, L]");

  struct SharedStorage {};
  using TensorStorage = SharedStorage;

  struct Arguments {
    typename ThreadEpilogueOp::Params thread{};
    ElementC const* ptr_C = nullptr;
    StrideC dC{};
    ElementD* ptr_D = nullptr;
    StrideD dD{};
    ProjectionOutputs emit{};
  };
  using Params = Arguments;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(
      [[maybe_unused]] ProblemShape const& _, Arguments const& args, [[maybe_unused]] void* workspace) {
    return args;
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status
  initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t, cutlass::HostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  template <class ProblemShape>
  static bool can_implement([[maybe_unused]] ProblemShape const&, [[maybe_unused]] Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  ProjectionEpilogue(Params const& params_, SharedStorage const& = SharedStorage())
      : params(params_), epilogue_op(params_.thread) {}

  CUTLASS_DEVICE bool is_source_needed() {
    return epilogue_op.is_source_needed();
  }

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

    static_assert(cute::rank(ProblemShapeMNKL{}) == 4, "ProblemShapeMNKL must be rank 4");
    static_assert(is_static<BlockShapeMNK>::value, "ThreadBlock tile shape must be static");

    auto M = get<0>(problem_shape_mnkl);
    auto N = get<1>(problem_shape_mnkl);
    auto L = get<3>(problem_shape_mnkl);

    auto stride_c = cutlass::epilogue::collective::detail::get_epilogue_stride<EpilogueSchedule>(params.dC);
    auto stride_d = cutlass::epilogue::collective::detail::get_epilogue_stride<EpilogueSchedule>(params.dD);

    Tensor mC_mnl = make_tensor(make_gmem_ptr(params.ptr_C), make_shape(M, N, L), stride_c);
    Tensor mD_mnl = make_tensor(make_gmem_ptr(params.ptr_D), make_shape(M, N, L), stride_d);
    Tensor gC_mnl = local_tile(mC_mnl, blk_shape_MNK, make_coord(_, _, _), Step<_1, _1, X>{});
    Tensor gD_mnl = local_tile(mD_mnl, blk_shape_MNK, make_coord(_, _, _), Step<_1, _1, X>{});

    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord_mnkl;
    Tensor gC = gC_mnl(_, _, m_coord, n_coord, l_coord);
    Tensor gD = gD_mnl(_, _, m_coord, n_coord, l_coord);

    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCgD = thr_mma.partition_C(gD);
    Tensor tCgC = thr_mma.partition_C(gC);

    static_assert(is_static<FrgLayout>::value, "Accumulator layout must be static");
    CUTE_STATIC_ASSERT_V(
        size(tCgD) == size(accumulators), "Accumulator count must have the same destination element count.");

    auto cD = make_identity_tensor(make_shape(unwrap(shape<0>(gD)), unwrap(shape<1>(gD))));
    Tensor tCcD = thr_mma.partition_C(cD);

    if constexpr (kEmitMode != 0) {
      const int m_base = m_coord * size<0>(blk_shape_MNK);

      const int n_base = n_coord * size<1>(blk_shape_MNK) + kNOffset;
      int fam = FAM_Y;
      if (n_base >= kW64Begin)
        fam = FAM_W64;
      else if (n_base >= kIdxBegin)
        fam = FAM_IDX;
      else if (n_base >= kMainBegin)
        fam = FAM_MAIN;
      else if (n_base >= kWinBegin)
        fam = FAM_WIN;

      if (fam != FAM_Y) {
        const int res_m = get<0>(residue_mnk);
        const int res_n = get<1>(residue_mnk);
        const bool is_state = (fam == FAM_MAIN || fam == FAM_IDX);
        const int seg_begin = (fam == FAM_MAIN)  ? kMainBegin
                              : (fam == FAM_IDX) ? kIdxBegin
                              : (fam == FAM_WIN) ? kWinBegin
                                                 : kW64Begin;

        CUTLASS_PRAGMA_UNROLL
        for (int warp_m = 0; warp_m < size<1>(tCgD); ++warp_m) {
          CUTLASS_PRAGMA_UNROLL
          for (int mma_m = 0; mma_m < size<1>(shape<0>(tCgD)); ++mma_m) {
            const int mi = get<0>(tCcD(make_coord(Int<0>{}, mma_m, Int<0>{}), warp_m, Int<0>{}));
            if (mi >= res_m) continue;
            const int row = m_base + mi;

            float* __restrict__ dst_row = nullptr;
            if (is_state) {
              const int e_row = fam == FAM_MAIN ? params.emit.main_state_row[row] : params.emit.idx_state_row[row];
              if (e_row < 0) continue;
              dst_row = fam == FAM_MAIN ? params.emit.main_state + size_t(e_row) * kMainWidth
                                        : params.emit.idx_state + size_t(e_row) * kIdxWidth;
            } else {
              dst_row = (fam == FAM_WIN) ? params.emit.win_y2 + (size_t)row * kWinWidth : params.emit.w64;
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
                  v.x = __bfloat162float(__float2bfloat16_rn(v.x));
                  v.y = __bfloat162float(__float2bfloat16_rn(v.y));
                  if (fam == FAM_W64) {
                    v.x *= params.emit.w64_scale;
                    v.y *= params.emit.w64_scale;
                    auto* out = reinterpret_cast<__nv_bfloat162*>(params.emit.w64);
                    out[(row * kW64Width + seg) / 2] = __floats2bfloat162_rn(v.x, v.y);
                    continue;
                  }
                }
                *reinterpret_cast<float2*>(dst_row + seg) = v;
              }
            }
          }
        }
        return;
      }
    }

    if (epilogue_op.is_source_needed()) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(accumulators); ++i) {
        if (elem_less(tCcD(i), make_coord(get<0>(residue_mnk), get<1>(residue_mnk)))) {
          tCgD(i) = epilogue_op(accumulators(i), tCgC(i));
        }
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int warp_m = 0; warp_m < size<1>(tCgD); ++warp_m) {
        CUTLASS_PRAGMA_UNROLL
        for (int mma_m = 0; mma_m < size<1>(shape<0>(tCgD)); ++mma_m) {
          if (kIsAlignedN) {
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
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int warp_n = 0; warp_n < size<2>(tCgD); ++warp_n) {
              CUTLASS_PRAGMA_UNROLL
              for (int mma_n = 0; mma_n < size<2>(shape<0>(tCgD)); ++mma_n) {
                auto condition = elem_less(
                    tCcD(make_coord(Int<0>{}, mma_m, mma_n), warp_m, warp_n),
                    make_coord(get<0>(residue_mnk), get<1>(residue_mnk)));
                if (condition) {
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
    }
  }

 private:
  Params params;
  ThreadEpilogueOp epilogue_op;
};

}  // namespace flash_projection
