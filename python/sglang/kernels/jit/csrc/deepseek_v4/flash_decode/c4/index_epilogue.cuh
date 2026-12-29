#pragma once
#include "../index_tile.cuh"
#include <type_traits>

namespace flash_kv::gemm {
// Forward the converted index query directly through shared memory.
template <class OriginalEpilogue>
class IndexSharedBF16Epilogue {
 public:
  using Params = typename OriginalEpilogue::Params;
  using ThreadEpilogueOp = typename OriginalEpilogue::ThreadEpilogueOp;
  using EpilogueSchedule = typename OriginalEpilogue::EpilogueSchedule;
  using ElementD = typename OriginalEpilogue::ElementD;
  using FragmentAccumulator = typename OriginalEpilogue::FragmentAccumulator;
  using VectorType = typename OriginalEpilogue::VectorType;
  using CopyAtomR2G = typename OriginalEpilogue::CopyAtomR2G;
  static constexpr bool kIsAlignedN = OriginalEpilogue::kIsAlignedN;
  static constexpr int kOutputAlignment = OriginalEpilogue::kOutputAlignment;
  static_assert(std::is_same_v<ElementD, cutlass::bfloat16_t> && kOutputAlignment == 2 && kIsAlignedN);
  CUTLASS_HOST_DEVICE explicit IndexSharedBF16Epilogue(Params const& p) : params(p), epilogue_op(p.thread) {}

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
    // Reuse the BF16 pair written to global memory.
    // Its caller has retired the mainloop scratch via the post-dequant CTA join.
    auto emit_shared_pair = [&](auto const& output_array, int mma_m, int mma_n, int warp_m, int warp_n) {
      {
        static_assert(
            sizeof(ElementD) == 2 && kOutputAlignment == 2,
            "Shared forwarding requires the original BF16 pair epilogue");
        auto coord = tCcD(make_coord(Int<0>{}, mma_m, mma_n), warp_m, warp_n);
        auto* dst = reinterpret_cast<ElementD*>(smem_buf) + int(get<0>(coord)) * int(size<1>(blk_shape_MNK)) +
                    int(get<1>(coord));
        *reinterpret_cast<VectorType*>(dst) = *reinterpret_cast<VectorType const*>(output_array.data());
      }
    };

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
                  emit_shared_pair(output_array, mma_m, mma_n, warp_m, warp_n);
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
                  emit_shared_pair(output_array, mma_m, mma_n, warp_m, warp_n);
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
}  // namespace flash_kv::gemm
