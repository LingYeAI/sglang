// FP8 projection tile types for per-channel weights and per-token activations.
#pragma once

#include "epilogue.cuh"
#include "tile_workers.cuh"

namespace flash_projection {

using namespace cute;

template <
    int32_t SHAPE_N,
    int32_t SHAPE_K,
    int32_t BLOCK_M,
    int32_t BLOCK_N,
    int32_t BLOCK_K,
    int32_t WARP_M,
    int32_t WARP_N,
    int32_t kNumStages,
    int kEmitMode = 0,
    int kNOffset = 0,
    int kTileWorkers = 1,
    bool kSingleTask = false>
class Fp8GemmTypes {
 public:
  using ElementAB = cutlass::float_e4m3_t;
  using ElementAcc = float;
  using ElementA = ElementAB;
  using ElementB = ElementAB;
  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
  static constexpr int WarpOnM = BLOCK_M / WARP_M;
  static constexpr int WarpOnN = BLOCK_N / WARP_N;

  using MmaInst = typename cutlass::gemm::config::
      GetAiuMmaInst<typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag, ElementAB, ElementAB, ElementAcc>::type;
  using TiledMma = TiledMMA<
      MMA_Atom<MmaInst>,
      Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
      Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _32>>;  // e4m3 atom K = 32

  using KernelSchedule = cute::
      conditional_t<kTileWorkers == 1, cutlass::gemm::KernelAiuMultistage, TileSchedule<kTileWorkers, kSingleTask>>;
  using DispatchPolicy = cutlass::gemm::MainloopAcomputeAiuA8W8<kNumStages, KernelSchedule>;

  static constexpr bool TransA = false;
  static constexpr bool TransB = false;
  static constexpr int SmemLayoutStageStrideA = BLOCK_M * BLOCK_K;
  static constexpr int SmemLayoutStageStrideB = BLOCK_N * BLOCK_K;

  using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      ElementA,
      TransA,
      Int<BLOCK_M>,
      Int<BLOCK_K>,
      false,
      SmemLayoutStageStrideA>;
  using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      ElementB,
      TransB,
      Int<BLOCK_N>,
      Int<BLOCK_K>,
      true,
      SmemLayoutStageStrideB>;
  using SmemLayoutAtomA = typename DefaultOperandA::SmemLayoutAtom;
  using SmemCopyAtomA = typename DefaultOperandA::SmemCopyAtom;
  using GmemTiledCopyA = typename DefaultOperandA::GmemTiledCopy;
  using SmemLayoutAtomB = typename DefaultOperandB::SmemLayoutAtom;
  using SmemCopyAtomB = typename DefaultOperandB::SmemCopyAtom;
  using GmemTiledCopyB = typename DefaultOperandB::GmemTiledCopy;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      DispatchPolicy,
      TileShape,
      ElementA,
      cutlass::detail::TagToStrideA_t<LayoutA>,
      ElementB,
      cutlass::detail::TagToStrideB_t<LayoutB>,
      TiledMma,
      GmemTiledCopyA,
      SmemLayoutAtomA,
      SmemCopyAtomA,
      cute::identity,
      GmemTiledCopyB,
      SmemLayoutAtomB,
      SmemCopyAtomB,
      cute::identity>;

  static constexpr bool IsAlignedN = (SHAPE_N % BLOCK_N == 0);

  using CollectiveEpilogue = ProjectionEpilogue<
      cutlass::detail::TagToStrideA_t<LayoutC>,
      cutlass::detail::TagToStrideA_t<LayoutC>,
      cutlass::epilogue::thread::
          LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
      cutlass::gemm::EpilogueDefault,
      IsAlignedN,
      kEmitMode,
      kNOffset,
      (SHAPE_K == 4096 ? 1024 : 1536)>;
};
}  // namespace flash_projection
