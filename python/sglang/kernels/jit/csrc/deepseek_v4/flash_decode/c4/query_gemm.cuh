#pragma once
#include <stdexcept>
#include <type_traits>
// Use only the BF16 kernel skeleton to avoid duplicate CUTLASS template definitions.
#include <deep_gemm/impls/bf16_gemm_cutlass3.cuh>

#include "../index_tile.cuh"
#include "../projection/bf16_gemm.cuh"
#include "../projection/fp8_collective.cuh"
#include "../projection/fp8_types.cuh"
#include "index_epilogue.cuh"
namespace flash_kv::gemm {
using namespace cute;
enum class Family : int { Main, Index };
template <int N, int K, int BM = 32, int BN = 64, int BK = 128, int ST = 3, int WM = 16, int WN = 16>
struct QueryTile {
  static constexpr int kM = BM, kN = BN, kK = K, kIndexWidth = 8192;
  static constexpr int kStages = ST;
  static_assert(N > kIndexWidth && (N - kIndexWidth) % 512 == 0);
  static_assert(N % BN == 0 && kIndexWidth % BN == 0 && K % BK == 0 && K / BK >= kStages);
  using Types = flash_projection::Fp8GemmTypes<N, K, BM, BN, BK, WM, WN, kStages>;
  using Mainloop = typename Types::CollectiveMainloop;
  using TileShape = typename Types::TileShape;
  using ProblemShape = Shape<int, int, int, int>;
  using StrideD = cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>;
  using Epilogue = flash_projection::ProjectionEpilogue<
      StrideD,
      StrideD,
      cutlass::epilogue::thread::
          LinearCombination<cutlass::bfloat16_t, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>,
      cutlass::gemm::EpilogueDefault,
      true,
      0>;
  static constexpr int kThreads = CUTE_STATIC_V(size(typename Mainloop::TiledMma{}));
  using SharedStorage = typename Mainloop::SharedStorage;
  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  struct Params {
    int m = 0;
    typename Mainloop::Params mainloop{};
    typename Epilogue::Params epilogue{};
  };
  static Params make_params(int m, void* a, void* b, float* sa, float* sb, void* out, int out_stride) {
    Params p;
    p.m = m;
    auto da = cutlass::make_cute_packed_stride(typename Mainloop::StrideA{}, make_shape(m, K, 1));
    auto db = cutlass::make_cute_packed_stride(typename Mainloop::StrideB{}, make_shape(N, K, 1));
    p.mainloop = {
        reinterpret_cast<typename Mainloop::ElementA*>(a),
        da,
        reinterpret_cast<typename Mainloop::ElementB*>(b),
        db,
        sa,
        sb};
    StrideD dd{out_stride, Int<1>{}, m * out_stride};
    p.epilogue = {{1, 0}, nullptr, dd, reinterpret_cast<cutlass::bfloat16_t*>(out), dd, {}};
    return p;
  }
  template <bool Synchronize = true, bool SharedIndexInput = false>
  CUTLASS_DEVICE static void run(Params const& p, int m_tile, int n_tile, Family family, char* smem) {
    const int n = n_tile + (family == Family::Main ? kIndexWidth / BN : 0);
    const int tid = int(threadIdx.x);
    auto coord = make_coord(m_tile, n, _, 0);
    auto ps = ProblemShape{p.m, N, K, 1};
    Mainloop mainloop(p.mainloop, take<0, 3>(ps));
    auto input = mainloop.load_init(ps, coord, p.mainloop, p.m, 0, 0, p.mainloop.ptr_A, p.mainloop.ptr_B);
    Tensor gA = get<0>(input);
    Tensor gB = get<1>(input);
    auto residue =
        make_tuple(p.m - int(size<0>(gA)) * m_tile, N - int(size<0>(gB)) * n, K - int(size<1>(gA)) * int(size<2>(gA)));
    typename Mainloop::TiledMma mma;
    Tensor accum = partition_fragment_C(mma, take<0, 2>(TileShape{}));
    clear(accum);
    auto iter = make_coord_iterator(0, shape<2>(gA));
    mainloop(accum, input, accum, iter, K / BK, residue, tid, smem);
    using SelectedEpilogue = cute::conditional_t<SharedIndexInput, IndexSharedBF16Epilogue<Epilogue>, Epilogue>;
    SelectedEpilogue epi(p.epilogue);
    if constexpr (SharedIndexInput) {
      using Landing = IndexSharedTileLayout<BN, BM>;
      static_assert(
          Synchronize && BM == Landing::kRows && kThreads == 256,
          "The shared index tile requires a synchronized 256-thread CTA");
      static_assert(
          !flash_projection::TileWorkerCount<typename Types::KernelSchedule>::single_task,
          "The post-dequant whole-CTA join must retire the mainloop scratch");
      static_assert(sizeof(SharedStorage) >= Landing::kBytes);
    }
    epi(ps, TileShape{}, coord, accum, mma, residue, tid, smem);
    cp_async_wait<0>();
    if constexpr (Synchronize) __syncthreads();
  }
};

}  // namespace flash_kv::gemm
