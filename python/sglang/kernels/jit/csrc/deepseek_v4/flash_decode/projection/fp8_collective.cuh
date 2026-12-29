#pragma once
#include "tile_workers.cuh"
// Projection worker extension: use worker-local warp IDs and named barriers;
// A single worker uses CTA-wide synchronization.

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#ifndef INT8_NVRTC
#include <deep_gemm/tix/utils.cuh>
#endif
#include <cute/ppu_util.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils_cutlass3.cuh>
#include <deep_gemm/scheduler/scheduler_cutlass3.cuh>

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"
#include "cute/tensor_predicate.hpp"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/mma.h"
#include "cutlass/cutlass.h"
#include "cutlass/detail/layout.hpp"
#include "cutlass/gemm/collective/collective_mma.hpp"
#include "tools/util/include/cutlass/util/packed_stride.hpp"
#include <ppu_include.hpp>
using namespace cute;
namespace cutlass::gemm {

template <int Stages_, typename Schedule_ = KernelAiuMultistage>
struct MainloopAcomputeAiuA8W8 {
  constexpr static int Stages = Stages_;
  using ArchTag = typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag;
  using Schedule = Schedule_;
  using ClusterShape = Shape<_1, _1, _1>;
};

template <int Stages_, typename Schedule_ = KernelAiuMultistageOverlapPrologue>
struct MainloopAcomputeAiuA8W8OverlapPrologue {
  constexpr static int Stages = Stages_;
  using ArchTag = typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag;
  using Schedule = Schedule_;
  using ClusterShape = Shape<_1, _1, _1>;
};

}  // namespace cutlass::gemm
namespace cutlass::gemm::collective {

template <
    int Stages,
    class KernelSchedule,
    class TileShape_,
    class ElementA_,
    class StrideA_,
    class ElementB_,
    class StrideB_,
    class TiledMma_,
    class GmemTiledCopyA_,
    class SmemLayoutAtomA_,
    class SmemCopyAtomA_,
    class TransformA_,
    class GmemTiledCopyB_,
    class SmemLayoutAtomB_,
    class SmemCopyAtomB_,
    class TransformB_>
struct CollectiveMma<
    typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
    MainloopAcomputeAiuA8W8<Stages, KernelSchedule>,
    TileShape_,
    ElementA_,
    StrideA_,
    ElementB_,
    StrideB_,
    TiledMma_,
    GmemTiledCopyA_,
    SmemLayoutAtomA_,
    SmemCopyAtomA_,
    TransformA_,
    GmemTiledCopyB_,
    SmemLayoutAtomB_,
    SmemCopyAtomB_,
    TransformB_> {
  using DispatchPolicy = MainloopAcomputeAiuA8W8<Stages, KernelSchedule>;
  using TileShape = TileShape_;
  using ElementA = ElementA_;
  using StrideA = StrideA_;
  using ElementB = ElementB_;
  using StrideB = StrideB_;
  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using SmemCopyAtomA = SmemCopyAtomA_;
  using SmemCopyAtomB = SmemCopyAtomB_;
  using TransformA = TransformA_;
  using TransformB = TransformB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  using ElementScale = float;

  static_assert(rank(SmemLayoutAtomA{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert(
      (size<0>(TileShape{}) % size<0>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert(
      (size<2>(TileShape{}) % size<1>(SmemLayoutAtomA{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  static_assert(rank(SmemLayoutAtomB{}) == 2, "SmemLayoutAtom must be rank 2 (M/N, K)");
  static_assert(
      (size<1>(TileShape{}) % size<0>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");
  static_assert(
      (size<2>(TileShape{}) % size<1>(SmemLayoutAtomB{})) == 0, "SmemLayoutAtom must evenly divide tile shape.");

  using SmemLayoutA = decltype(tile_to_shape(
      SmemLayoutAtomA{}, make_shape(shape<0>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(
      SmemLayoutAtomB{}, make_shape(shape<1>(TileShape{}), shape<2>(TileShape{}), Int<DispatchPolicy::Stages>{})));

  // tile256x256 && !NT trans, use single warp to issue AIU LOAD
  static constexpr bool SplitAIU = size<0>(TileShape{}) != 256 || size<1>(TileShape{}) != 256 ||
                                   (is_same_v<StrideA, cutlass::detail::TagToStrideA_t<layout::ColumnMajor>> &&
                                    is_same_v<StrideB, cutlass::detail::TagToStrideB_t<layout::RowMajor>>);

  constexpr static uint32_t CTA_M = shape<0>(TileShape{});
  constexpr static uint32_t CTA_N = shape<1>(TileShape{});
  constexpr static uint32_t CTA_K = shape<2>(TileShape{});

  // Unpadded scales may lack the 16-byte alignment required for b32x4.
  using ScaleCopyAtomWidth = cute::uint32_t;
  static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMma{}));
  constexpr static uint32_t ScaleGranularity = sizeof(ScaleCopyAtomWidth) / sizeof(float);
  static constexpr int ScaleMsPerThread =
      cute::ceil_div(size<0>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});
  static constexpr int ScaleNsPerThread =
      cute::ceil_div(size<1>(TileShape{}), Int<MaxThreadsPerBlock * ScaleGranularity>{});

  static constexpr int MmaTileM = TiledMma().template tile_size_mnk<0>();
  static constexpr int MmaTileN = TiledMma().template tile_size_mnk<1>();

  using GmemTiledCopyScaleA = decltype(make_tiled_copy(
      Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
      Layout<Shape<Int<CTA_M / ScaleMsPerThread>, _1>>{},
      Layout<Shape<Int<ScaleMsPerThread>, _1>>{}));

  using GmemTiledCopyScaleB = decltype(make_tiled_copy(
      Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
      Layout<Shape<Int<CTA_N / ScaleNsPerThread>, _1>>{},
      Layout<Shape<Int<ScaleNsPerThread>, _1>>{}));

  using SmemLayoutAtomScale = Layout<Shape<Int<ScaleGranularity>, _1>>;
  using SmemLayoutScaleA = decltype(tile_to_shape(SmemLayoutAtomScale{}, make_shape(Int<CTA_M>{}, Int<1>{}, Int<1>{})));
  using SmemLayoutScaleB = decltype(tile_to_shape(SmemLayoutAtomScale{}, make_shape(Int<CTA_N>{}, Int<1>{}, Int<1>{})));

  using StrideScale = cute::Stride<_1, int64_t, int64_t>;

  static_assert(DispatchPolicy::Stages >= 2, "CpAsync mainloop must have at least 2 stages in the pipeline.");

  struct SharedStorage {
    cute::array_aligned<ElementA, cute::cosize_v<SmemLayoutA>> smem_a;
    cute::array_aligned<ElementB, cute::cosize_v<SmemLayoutB>> smem_b;
  };

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementScale const* ptr_scale_A;
    ElementScale const* ptr_scale_B;
  };

  using Params = Arguments;

  GmemTiledCopyA gmem_tiled_copy_A;
  GmemTiledCopyB gmem_tiled_copy_B;

  GmemTiledCopyScaleA gmem_tiled_copy_scaleA;
  GmemTiledCopyScaleB gmem_tiled_copy_scaleB;

  template <class ProblemShape>
  CUTLASS_DEVICE CollectiveMma(Params params, ProblemShape problem_shape_MNK) {
    static constexpr bool TransA = is_static<decltype(get<1>(params.dA))>::value ? false : true;
    static constexpr bool TransB = is_static<decltype(get<1>(params.dB))>::value ? false : true;

    auto M = get<0>(problem_shape_MNK);
    auto N = get<1>(problem_shape_MNK);
    auto K = get<2>(problem_shape_MNK);

    using TilerA = typename GmemTiledCopyA::Tiler_MN;
    using TilerB = typename GmemTiledCopyB::Tiler_MN;

    gmem_tiled_copy_A.desc_.template init<ElementA, TransA, get<0>(TilerA{}), get<1>(TilerA{})>(
        nullptr, M, K, params.dA);
    gmem_tiled_copy_B.desc_.template init<ElementB, TransB, get<0>(TilerB{}), get<1>(TilerB{})>(
        nullptr, N, K, params.dB);

    gmem_tiled_copy_scaleA = make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_M / ScaleMsPerThread>, _1>>{},
        Layout<Shape<Int<ScaleMsPerThread>, _1>>{});

    gmem_tiled_copy_scaleB = make_tiled_copy(
        Copy_Atom<PPU_CP_ASYNC_CACHEGLOBAL<ScaleCopyAtomWidth>, ElementScale>{},
        Layout<Shape<Int<CTA_N / ScaleNsPerThread>, _1>>{},
        Layout<Shape<Int<ScaleNsPerThread>, _1>>{});
  };

  template <class ProblemShape_MNKL, class BlockCoord_MNKL>
  CUTLASS_DEVICE auto load_init(
      ProblemShape_MNKL const& problem_shape_MNKL,
      BlockCoord_MNKL const& blk_coord_mnkl,
      Params const& params,
      int M,
      int offset_m,
      int64_t offset_b,
      ElementA const* ptr_A,
      ElementB const* ptr_B) {
    auto [_M, N, K, L] = problem_shape_MNKL;
    auto [m_coord, n_coord, _, l_coord] = blk_coord_mnkl;
    Tensor mA_mkl = make_tensor(make_gmem_ptr(ptr_A), make_shape(M, K, L), params.dA);
    Tensor mA_mk = make_mix_tensor_like(mA_mkl(_, _, l_coord));
    Tensor gA = local_tile(mA_mk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<_1, X, _1>{});  // (BLK_M,BLK_K,k)

    Tensor mB_nkl = make_tensor(make_gmem_ptr(ptr_B), make_shape(N, K, L), params.dB);
    Tensor mB_nk = make_mix_tensor_like(mB_nkl(_, _, l_coord));
    Tensor gB = local_tile(mB_nk, TileShape{}, take<0, 3>(blk_coord_mnkl), Step<X, _1, _1>{});  // (BLK_N,BLK_K,k)

    Tensor mSFA_mk = make_tensor(make_gmem_ptr(params.ptr_scale_A + offset_m), make_shape(M, 1));
    auto sfa_shape = make_shape(Int<CTA_M>{}, Int<1>{});
    Tensor gSFA = local_tile(mSFA_mk, sfa_shape, make_coord(m_coord, _));
    Tensor iSFA_mk = make_identity_tensor(sfa_shape);
    Tensor cSFA = local_tile(iSFA_mk, sfa_shape, make_coord(m_coord, _));

    Tensor mSFB_nk = make_tensor(make_gmem_ptr(params.ptr_scale_B + offset_b / K), make_shape(N, 1));
    auto sfb_shape = make_shape(Int<CTA_N>{}, Int<1>{});
    Tensor gSFB = local_tile(mSFB_nk, sfb_shape, make_coord(n_coord, _));
    Tensor iSFB_nk = make_identity_tensor(sfb_shape);
    Tensor cSFB = local_tile(iSFB_nk, sfb_shape, make_coord(n_coord, _));

    return cute::make_tuple(gA, gB, cute::make_tuple(gSFA, cSFA), cute::make_tuple(gSFB, cSFB));
  }

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const& _, Arguments const& args, void* workspace) {
    (void)workspace;
    return args;
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const& problem_shape, Arguments const& args) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(
      ProblemShape const& problem_shape,
      Arguments const& args,
      void* workspace,
      cudaStream_t stream,
      HostAdapter* cuda_adapter = nullptr) {
    return cutlass::Status::kSuccess;
  }
  template <

      class... Ts,
      class FrgTensorD,
      class FrgTensorC,
      class KTileIterator,
      class ResidueMNK>
  CUTLASS_DEVICE void operator()(
      FrgTensorD& accum,
      cute::tuple<Ts...> const& load_inputs,
      FrgTensorC const& src_accum,
      KTileIterator k_tile_iter,
      int k_tile_count,
      ResidueMNK residue_mnk,
      int thread_idx,
      char* smem_buf) {
    using namespace cute;

    static_assert(is_rmem<FrgTensorD>::value, "D tensor must be rmem resident.");
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    static_assert(rank(SmemLayoutA{}) == 3, "MainloopSm80CpAsync must have a pipeline mode in the smem layout.");
    static_assert(rank(SmemLayoutB{}) == 3, "MainloopSm80CpAsync must have a pipeline mode in the smem layout.");

    int warp_idx = __shfl_sync(0xffffffff, thread_idx >> 5, 0);

    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);

    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
    Tensor sA = make_tensor(make_smem_ptr(storage.smem_a.data()), SmemLayoutA{});  // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(storage.smem_b.data()), SmemLayoutB{});  // (BLK_N,BLK_K,PIPE)

    CUTE_STATIC_ASSERT_V(size<0>(gA) == size<0>(sA));
    CUTE_STATIC_ASSERT_V(size<1>(gA) == size<1>(sA));
    CUTE_STATIC_ASSERT_V(size<0>(gB) == size<0>(sB));
    CUTE_STATIC_ASSERT_V(size<1>(gB) == size<1>(sB));
    CUTE_STATIC_ASSERT_V(size<1>(sA) == size<1>(sB));
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sA));
    CUTE_STATIC_ASSERT_V(Int<DispatchPolicy::Stages>{} == size<2>(sB));

    auto gmem_thr_copy_A = gmem_tiled_copy_A.get_slice(thread_idx);
    auto gmem_thr_copy_B = gmem_tiled_copy_B.get_slice(thread_idx);

    Tensor tAgA = gmem_thr_copy_A.partition_S(gA);  // (ACPY,ACPY_M,ACPY_K,k)
    Tensor tAsA = gmem_thr_copy_A.partition_D(sA);  // (ACPY,ACPY_M,ACPY_K,PIPE)
    Tensor tBgB = gmem_thr_copy_B.partition_S(gB);  // (BCPY,BCPY_N,BCPY_K,k)
    Tensor tBsB = gmem_thr_copy_B.partition_D(sB);  // (BCPY,BCPY_N,BCPY_K,PIPE)

    Tensor gSFA = get<2, 0>(load_inputs);
    Tensor gSFB = get<3, 0>(load_inputs);
    Tensor cSFA = get<2, 1>(load_inputs);
    Tensor cSFB = get<3, 1>(load_inputs);

    int last_stage = k_tile_count % DispatchPolicy::Stages;
    ElementScale* scale_a_smem_ptr = reinterpret_cast<ElementScale*>(tAsA(_, _, _, last_stage).data().get());
    ElementScale* scale_b_smem_ptr = reinterpret_cast<ElementScale*>(tBsB(_, _, _, last_stage).data().get());
    Tensor sSA = make_tensor(make_smem_ptr(scale_a_smem_ptr), SmemLayoutScaleA{});
    Tensor sSB = make_tensor(make_smem_ptr(scale_b_smem_ptr), SmemLayoutScaleB{});

    auto gmem_thr_copy_scaleA = gmem_tiled_copy_scaleA.get_slice(thread_idx);
    auto gmem_thr_copy_scaleB = gmem_tiled_copy_scaleB.get_slice(thread_idx);

    Tensor tSgSA = gmem_thr_copy_scaleA.partition_S(gSFA);
    Tensor tSsSA = gmem_thr_copy_scaleA.partition_D(sSA);
    Tensor tSFAcSFA = gmem_thr_copy_scaleA.partition_S(cSFA);

    Tensor tSgSB = gmem_thr_copy_scaleB.partition_S(gSFB);
    Tensor tSsSB = gmem_thr_copy_scaleB.partition_D(sSB);
    Tensor tSFBcSFB = gmem_thr_copy_scaleB.partition_S(cSFB);

    Tensor tSpSA = make_tensor<bool>(shape(tSsSA));
    Tensor tSpSB = make_tensor<bool>(shape(tSsSB));
    for (int i = 0; i < size(tSpSA); ++i) {
      tSpSA(i) = get<0>(tSFAcSFA(i)) < get<0>(residue_mnk);
    }
    for (int i = 0; i < size(tSpSB); ++i) {
      tSpSB(i) = get<0>(tSFBcSFB(i)) < get<1>(residue_mnk);
    }
    bool scaleCopySendDone = false;

    // Start async loads for all pipes but the last
    CUTLASS_PRAGMA_UNROLL
    for (int k_pipe = 0; k_pipe < DispatchPolicy::Stages; ++k_pipe) {
      if (k_tile_count > 0) {
        copy_aiu<SplitAIU>(
            gmem_tiled_copy_A,
            tAgA(_, _, _, *k_tile_iter),
            tAsA(_, _, _, k_pipe),
            gmem_tiled_copy_B,
            tBgB(_, _, _, *k_tile_iter),
            tBsB(_, _, _, k_pipe),
            warp_idx);
      }
      cp_async_fence();
      --k_tile_count;
      ++k_tile_iter;
    }

    TiledMma tiled_mma;
    auto thr_mma = tiled_mma.get_thread_slice(thread_idx);
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_, _, 0));  // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB(_, _, 0));  // (MMA,MMA_N,MMA_K)

    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(src_accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(accum));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(src_accum));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));

    auto smem_tiled_copy_A = make_tiled_copy_A(SmemCopyAtomA{}, tiled_mma);
    auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(warp_idx * 32);
    Tensor tCsA = smem_thr_copy_A.partition_S(make_mix_tensor_like(sA));  // (CPY,CPY_M,CPY_K,PIPE)
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);               // (CPY,CPY_M,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCsA) == size<2>(tCrA_copy_view));

    auto smem_tiled_copy_B = make_tiled_copy_B(SmemCopyAtomB{}, tiled_mma);
    auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(warp_idx * 32);
    Tensor tCsB = smem_thr_copy_B.partition_S(make_mix_tensor_like(sB));  // (CPY,CPY_N,CPY_K,PIPE)
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);               // (CPY,CPY_N,CPY_K)
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(tCrB_copy_view));

    Tensor mma_acc = make_fragment_like<ElementAccumulator>(accum);
    clear(mma_acc);

    using SmemCopyLayoutScaleB = decltype(tile_to_shape(
        Layout<Shape<_1, Int<ScaleNsPerThread>>>{}, make_shape(Int<1>{}, Int<CTA_N>{}, Int<DispatchPolicy::Stages>{})));
    Tensor sSB_copy = make_tensor(sSB.data(), SmemCopyLayoutScaleB{});
    Tensor tCrSA = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSA(_, _, Int<0>{})));
    Tensor tCrSB = make_fragment_like<ElementScale>(thr_mma.partition_fragment_C(sSB_copy(_, _, Int<0>{})));

    using SmemCopyAtomScale = Copy_Atom<
        cute::AutoVectorizingCopyWithAssumedAlignment<cutlass::sizeof_bits<ElementScale>::value>,
        ElementScale>;
    auto smem_tiled_copy_ScaleA = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleA = smem_tiled_copy_ScaleA.get_thread_slice(thread_idx);
    Tensor tCsSA = smem_thr_copy_ScaleA.partition_S(sSA);
    Tensor tCrSA_copy_view = smem_thr_copy_ScaleA.retile_D(tCrSA);

    auto smem_tiled_copy_ScaleB = make_tiled_copy_C(SmemCopyAtomScale{}, tiled_mma);
    auto smem_thr_copy_ScaleB = smem_tiled_copy_ScaleB.get_thread_slice(thread_idx);
    Tensor tCsSB = smem_thr_copy_ScaleB.partition_S(sSB_copy);
    Tensor tCrSB_copy_view = smem_thr_copy_ScaleB.retile_D(tCrSB);

    int smem_pipe_read = 0;
    int smem_pipe_write = 0;

    Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read);
    Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);
    Tensor tCsSA_p = tCsSA(_, _, _, smem_pipe_read);
    Tensor tCsSB_p = tCsSB(_, _, _, smem_pipe_read);

    auto K_BLOCK_MAX = size<2>(tCrA_copy_view);
    auto K_ATOM_PER_COPY = size<2>(tCrA) / size<2>(tCrA_copy_view);

    if (K_BLOCK_MAX > 1) {
      cp_async_wait<DispatchPolicy::Stages - 1>();
      flash_projection::sync_tile_workers<KernelSchedule, CUTE_STATIC_V(size(TiledMma{}))>();

      copy(smem_tiled_copy_A, tCsA_p(_, _, Int<0>{}), tCrA_copy_view(_, _, Int<0>{}));
      copy(smem_tiled_copy_B, tCsB_p(_, _, Int<0>{}), tCrB_copy_view(_, _, Int<0>{}));
    }

    auto process_kblock_iterations = [&](int k_block) {
      if (k_block == K_BLOCK_MAX - 1) {
        tCsA_p = tCsA(_, _, _, smem_pipe_read);
        tCsB_p = tCsB(_, _, _, smem_pipe_read);
      }

      auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;
      copy(smem_tiled_copy_A, tCsA_p(_, _, k_block_next), tCrA_copy_view(_, _, k_block_next));
      copy(smem_tiled_copy_B, tCsB_p(_, _, k_block_next), tCrB_copy_view(_, _, k_block_next));

      CUTLASS_PRAGMA_UNROLL
      for (int k_loop = 0; k_loop < K_ATOM_PER_COPY; k_loop++) {
        auto atom_idx = k_block * K_ATOM_PER_COPY + k_loop;
        cute::transform(tCrA(_, _, atom_idx), TransformA{});
        cute::transform(tCrB(_, _, atom_idx), TransformB{});
        cute::gemm(tiled_mma, mma_acc, tCrA(_, _, atom_idx), tCrB(_, _, atom_idx), mma_acc);
      }

      if (k_block == K_BLOCK_MAX - 2) {
        cp_async_wait<DispatchPolicy::Stages - 2>();

        flash_projection::sync_tile_workers<KernelSchedule, CUTE_STATIC_V(size(TiledMma{}))>();

        if (k_tile_count > 0) {
          copy_aiu<SplitAIU>(
              gmem_tiled_copy_A,
              tAgA(_, _, _, *k_tile_iter),
              tAsA(_, _, _, smem_pipe_write),
              gmem_tiled_copy_B,
              tBgB(_, _, _, *k_tile_iter),
              tBsB(_, _, _, smem_pipe_write),
              warp_idx);
        } else if (scaleCopySendDone == false) {
          copy_if(gmem_tiled_copy_scaleA, tSpSA, tSgSA(_, _, _, 0), tSsSA(_, _, _, 0));
          copy_if(gmem_tiled_copy_scaleB, tSpSB, tSgSB(_, _, _, 0), tSsSB(_, _, _, 0));
          scaleCopySendDone = true;
        }
        cp_async_fence();

        --k_tile_count;
        ++k_tile_iter;
        // Advance here to handle K_BLOCK_MAX == 1 without a register pipeline.
        ++smem_pipe_read;
        smem_pipe_read = (smem_pipe_read == DispatchPolicy::Stages) ? 0 : smem_pipe_read;
        smem_pipe_write = smem_pipe_read;
      }
    };

    for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) { process_kblock_iterations(k_block); });

    CUTLASS_PRAGMA_NO_UNROLL
    while (k_tile_count > -(DispatchPolicy::Stages)) {
      // Keep k_block a compile-time constant for tile indexing.
      for_each(make_int_sequence<K_BLOCK_MAX>{}, [&](auto k_block) { process_kblock_iterations(k_block); });
    }

    cp_async_wait<0>();
    flash_projection::sync_tile_workers<KernelSchedule, CUTE_STATIC_V(size(TiledMma{}))>();

    copy(smem_tiled_copy_ScaleA, tCsSA_p(_, _, Int<0>{}), tCrSA_copy_view(_, _, Int<0>{}));
    copy(smem_tiled_copy_ScaleB, tCsSB_p(_, Int<0>{}, _), tCrSB_copy_view(_, Int<0>{}, _));

    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < cute::size<2>(accum); ++n) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < cute::size<1>(accum); ++m) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < cute::size<0>(accum); ++i) {
          accum(i, m, n) = mma_acc(i, m, n) * tCrSA(i, m, Int<0>{}) * tCrSB(i, Int<0>{}, n);
        }
      }
    }

    // Single-task workers never reuse this storage. The pre-scale-read wait/sync
    // above is still required; only the post-dequantization rendezvous is omitted.
    if constexpr (!flash_projection::TileWorkerCount<KernelSchedule>::single_task) {
      flash_projection::sync_tile_workers<KernelSchedule, CUTE_STATIC_V(size(TiledMma{}))>();
    }
  }
};

}  // namespace cutlass::gemm::collective
