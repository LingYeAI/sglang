#pragma once

#include "epilogue.cuh"
#include "tile_workers.cuh"

namespace flash_projection {

using namespace cute;

template <
    uint32_t SHAPE_N,
    uint32_t SHAPE_K,
    uint32_t BLOCK_M,
    uint32_t BLOCK_N,
    uint32_t BLOCK_K,
    uint32_t WARP_M,
    uint32_t WARP_N,
    uint32_t kNumStages,
    int kEmitMode = 0,
    int kNOffset = 0,
    int kTileWorkers = 1,
    bool kSingleTask = false>
class Bf16Gemm {
 public:
  using ElementA = cutlass::bfloat16_t;
  using ElementB = cutlass::bfloat16_t;
  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using ElementCompute = float;

  using TileShape = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
  using WarpShape = Shape<Int<WARP_M>, Int<WARP_N>, Int<BLOCK_K>>;
  static constexpr int WarpOnM = BLOCK_M / WARP_M;
  static constexpr int WarpOnN = BLOCK_N / WARP_N;

  using MmaInst = typename cutlass::gemm::config::GetAiuMmaInst<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      cutlass::bfloat16_t,
      cutlass::bfloat16_t,
      float>::type;
  using TiledMma = TiledMMA<
      MMA_Atom<MmaInst>,
      Layout<Shape<Int<WarpOnM>, Int<WarpOnN>, _1>>,
      Tile<Int<WarpOnM * 16>, Int<WarpOnN * 16>, _16>>;

  using KernelSchedule = cute::
      conditional_t<kTileWorkers == 1, cutlass::gemm::KernelAiuMultistage, TileSchedule<kTileWorkers, kSingleTask>>;
  using DispatchPolicy = cutlass::gemm::MainloopPPUAiuOpt<kNumStages, KernelSchedule>;

  static constexpr bool TransA = cutlass::platform::is_same<LayoutA, cutlass::layout::RowMajor>::value ? false : true;
  static constexpr bool TransB =
      cutlass::platform::is_same<LayoutB, cutlass::layout::ColumnMajor>::value ? false : true;
  static constexpr int SmemStrideA = BLOCK_M * BLOCK_K;
  static constexpr int SmemStrideB = BLOCK_N * BLOCK_K;
  using DefaultOperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      ElementA,
      TransA,
      Int<BLOCK_M>,
      Int<BLOCK_K>,
      false,
      SmemStrideA>;
  using DefaultOperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      ElementB,
      TransB,
      Int<BLOCK_N>,
      Int<BLOCK_K>,
      true,
      SmemStrideB>;

  using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<
      typename cutlass::gemm::MainloopPPUAiuOpt<2>::ArchTag,
      DispatchPolicy,
      TileShape,
      ElementA,
      cutlass::detail::TagToStrideA_t<LayoutA>,
      ElementB,
      cutlass::detail::TagToStrideB_t<LayoutB>,
      TiledMma,
      typename DefaultOperandA::GmemTiledCopy,
      typename DefaultOperandA::SmemLayoutAtom,
      typename DefaultOperandA::SmemCopyAtom,
      cute::identity,
      typename DefaultOperandB::GmemTiledCopy,
      typename DefaultOperandB::SmemLayoutAtom,
      typename DefaultOperandB::SmemCopyAtom,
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
