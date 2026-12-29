#pragma once

#include "../c128/epilogue.cuh"
#include "bf16_gemm.cuh"
#include "fp8_collective.cuh"
#include "fp8_types.cuh"
#include "mainloop.cuh"
#include "query_norm_quant.cuh"

namespace flash_projection {
using namespace cute;

struct QueryNormParams {
  const float* gamma{nullptr};
  uint8_t* payload{nullptr};
  float* scales{nullptr};
  unsigned int* event{nullptr};  // [ready projection tiles, normalized rows, quantized inputs]
  float eps{1.0e-6f};
};

// One CTA per CU. Workers 0-3 each process one full-K projection tile.
// Workers 4-7 quantize the input and then normalize the projected query.
template <bool C4>
class MixedProjection {
 public:
  static constexpr int SHAPE_N_FP8 = 1536, SHAPE_N_BF16 = C4 ? 2624 : 1024;
  static constexpr int SHAPE_K = 4096, BLOCK_M = 16, BN8 = 32, BN16 = 32;
  static constexpr int BK8 = 128, BK16 = 64;
  static constexpr int ST8 = C4 ? 4 : 3, ST16 = C4 ? 6 : 5;
  static constexpr int kTileWorkers = 8;
  static constexpr int SHAPE_N = SHAPE_N_FP8 + SHAPE_N_BF16;
  static constexpr uint32_t kFp8NBlocks = SHAPE_N_FP8 / BN8;
  static constexpr uint32_t kBf16NBlocks = SHAPE_N_BF16 / BN16;
  static constexpr uint32_t kUnitsPerM = kFp8NBlocks + kBf16NBlocks;
  static constexpr uint32_t kQTiles = 1024 / BN8;
  static constexpr uint32_t kBf16NBase = SHAPE_N_FP8 / BN16;

  using ProblemShape = Shape<int, int, int, int>;

  using Fp8Half = Fp8GemmTypes<SHAPE_N_FP8, SHAPE_K, BLOCK_M, BN8, BK8, 16, 16, ST8, 4, 0, kTileWorkers, true>;
  using Fp8Mainloop = typename Fp8Half::CollectiveMainloop;
  using Fp8TileShape = typename Fp8Half::TileShape;
  using Fp8TiledMma = typename Fp8Mainloop::TiledMma;

  using Bf16Half = Bf16Gemm<SHAPE_N_BF16, SHAPE_K, BLOCK_M, BN16, BK16, 16, 16, ST16, 4, 0, kTileWorkers, true>;
  using Bf16Mainloop = MaybeGroupLocal<typename Bf16Half::CollectiveMainloop, true>;
  using Bf16TileShape = typename Bf16Half::TileShape;
  using Bf16TiledMma = typename Bf16Half::TiledMma;

  using ElementC = cutlass::bfloat16_t;
  using ElementD = ElementC;
  using LayoutC = cutlass::layout::RowMajor;
  using Stride = cutlass::detail::TagToStrideA_t<LayoutC>;
  using OutputOp = cutlass::epilogue::thread::
      LinearCombination<ElementC, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing>;
  using Schedule = cutlass::gemm::EpilogueDefault;
  using CollectiveEpilogue = std::conditional_t<
      C4,
      ProjectionEpilogue<Stride, Stride, OutputOp, Schedule, true, 4, 0, 1024>,
      sail_c128::C128Epilogue<Stride, Stride, OutputOp, Schedule>>;
  static constexpr uint32_t kWorkerThreads = 64;
  static_assert(CUTE_STATIC_V(size(Fp8TiledMma{})) == kWorkerThreads);
  static_assert(CUTE_STATIC_V(size(Bf16TiledMma{})) == kWorkerThreads);
  static constexpr uint32_t MaxThreadsPerBlock = kWorkerThreads * kTileWorkers;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr int kKTilesPerGroup8 = SHAPE_K / BK8;
  static constexpr int kKTilesPerGroup16 = SHAPE_K / BK16;
  struct WorkerStorage {
    union {
      typename Fp8Mainloop::SharedStorage fp8;
      typename Bf16Mainloop::SharedStorage bf16;
      typename CollectiveEpilogue::SharedStorage epilogue;
    } tensors;
  };
  struct SharedStorage {
    WorkerStorage workers[4];
    flash_query_norm::QueryNormScratch query_norm;
  };
  static constexpr int SharedStorageSize = sizeof(SharedStorage);
  static_assert(offsetof(SharedStorage, query_norm) == 4 * sizeof(WorkerStorage));

  struct Params {
    ProblemShape problem_shape{};
    typename Fp8Mainloop::Params mainloop8{};
    typename Bf16Mainloop::Params mainloop16{};
    typename CollectiveEpilogue::Params epilogue{};
    QueryNormParams query_norm{};
  };

  static dim3 get_grid_shape() {
    return dim3(39, 1, 1);
  }
  static dim3 get_block_shape() {
    return dim3(MaxThreadsPerBlock, 1, 1);
  }

  CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
    const int worker = __shfl_sync(0xffffffff, int(threadIdx.x) / int(kWorkerThreads), 0);
    const int thread_idx_cta = int(threadIdx.x) % int(kWorkerThreads);
    const int M = get<0>(params.problem_shape);
    if (worker >= 4) {
      if (blockIdx.x < M) {
        const int local_tid = (worker - 4) * int(kWorkerThreads) + thread_idx_cta;
        run_iq_row(params, smem_buf, local_tid);
        if constexpr (C4) __ppu_barrier_sync(11, 320);
        normalize_query_row(params, smem_buf, M, local_tid);
      }
      return;
    }
    smem_buf += worker * sizeof(WorkerStorage);
    uint32_t work = kUnitsPerM;
    if constexpr (C4) {
      // Balance 48 FP8 and 82 BF16 tiles across 39 CTAs. Worker 0
      // completes a query tile before joining the row barrier.
      const uint32_t cta = uint32_t(blockIdx.x);
      if (cta < 22u) {
        if (worker == 0u)
          work = cta;
        else if (worker == 1u)
          work = kFp8NBlocks + cta;
        else if (worker == 2u)
          work = kFp8NBlocks + 22u + cta;
      } else if (cta < 35u) {
        if (worker == 0u)
          work = cta;
        else if (worker == 1u)
          work = kFp8NBlocks + 22u + cta;
        else if (worker == 2u)
          work = kFp8NBlocks + 35u + cta;
        else if (worker == 3u)
          work = 13u + cta;
      } else {
        if (worker == 0u)
          work = kFp8NBlocks + 35u + cta;
        else if (worker == 1u)
          work = kFp8NBlocks + 39u + cta;
        else if (worker == 2u)
          work = kFp8NBlocks + 43u + cta;
      }
      work = __shfl_sync(0xffffffff, work, 0);
    } else {
      // C128 has only 32 BF16 tiles. Start those before the FP8 inputs are ready.
      const uint32_t cta = __shfl_sync(0xffffffff, uint32_t(blockIdx.x), 0);
      if (worker == 0) {
        work = (cta < 32u) ? (48u + cta) : (cta - 32u);
      } else if (worker == 1) {
        work = (cta < 7u) ? (32u + cta) : ((cta < 32u) ? cta : (39u + cta - 32u));
      } else if (worker == 2 && (cta == 5u || cta == 6u)) {
        work = 46u + (cta - 5u);
      }
    }
    if (work >= kUnitsPerM) return;
    if (work < kFp8NBlocks) {
      if (thread_idx_cta == 0) {
        while (*reinterpret_cast<volatile unsigned int*>(params.query_norm.event + 2) < unsigned(M)) {
        }
        __threadfence();
      }
      sync_tile_workers<TileSchedule<kTileWorkers>, kWorkerThreads>();
      // Window tiles acknowledge the input before the counter can be reused.
      if (work >= kQTiles && thread_idx_cta == 0) atomicAdd(params.query_norm.event, 1u);
      run_fp8_tile(params, smem_buf, thread_idx_cta, M, 0, work);
      if (work < kQTiles) notify_q_tile(params, thread_idx_cta);
    } else {
      run_bf16_tile(params, smem_buf, thread_idx_cta, M, 0, work - kFp8NBlocks);
    }
    if constexpr (C4) {
      if (worker == 0 && blockIdx.x < M) __ppu_barrier_sync(11, 320);
    }
  }

 private:
  CUTLASS_DEVICE void notify_q_tile(Params const& params, int local_tid) {
    // The event may publish only after every lane's q_lora output store.
    sync_tile_workers<TileSchedule<kTileWorkers>, kWorkerThreads>();
    if (local_tid == 0) {
      __threadfence();
      atomicAdd(params.query_norm.event, 1u);
    }
  }

  CUTLASS_DEVICE void run_iq_row(Params const& params, char* block_smem, int local_tid) {
    constexpr int kIqBarrier = 10;
    const int row = int(blockIdx.x);
    auto& s = *reinterpret_cast<flash_query_norm::QueryNormScratch*>(block_smem + 4 * sizeof(WorkerStorage));
    const __nv_bfloat16* inp = reinterpret_cast<const __nv_bfloat16*>(params.mainloop16.ptr_A) + int64_t(row) * SHAPE_K;
    uint8_t* outp = reinterpret_cast<uint8_t*>(const_cast<typename Fp8Mainloop::ElementA*>(params.mainloop8.ptr_A)) +
                    int64_t(row) * SHAPE_K;
    float* scale_out = const_cast<float*>(params.mainloop8.ptr_scale_A);

    float vals[2][8];
    float maximum = 0.f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const int d = (g * 256 + local_tid) * 8;
      const uint4 packed = *reinterpret_cast<const uint4*>(inp + d);
      const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        float v0 = __uint_as_float(words[pair] << 16);
        float v1 = __uint_as_float(words[pair] & 0xffff0000u);
        vals[g][2 * pair] = v0;
        vals[g][2 * pair + 1] = v1;
        maximum = fmaxf(maximum, fabsf(v0));
        maximum = fmaxf(maximum, fabsf(v1));
      }
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
    }
    const int lane = local_tid & 31;
    if (lane == 0) s.partial[local_tid >> 5] = maximum;
    __ppu_barrier_sync(kIqBarrier, 256);

    float wm = (lane < 8) ? s.partial[lane] : 0.f;
#pragma unroll
    for (int delta = 4; delta > 0; delta >>= 1) {
      wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, delta));
    }
    wm = __shfl_sync(0xffffffffu, wm, 0);
    const float scale = __fmul_rn(wm, 1.f / 448.f);
    if (local_tid == 0) scale_out[row] = scale;
    const float inv = (scale == 0.f) ? 0.f : (1.f / scale);

#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const int d = (g * 256 + local_tid) * 8;
      uint32_t packed[2] = {0u, 0u};
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const uint32_t two = __nv_cvt_float2_to_fp8x2(
            make_float2(vals[g][2 * pair] * inv, vals[g][2 * pair + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        packed[pair >> 1] |= (two << ((pair & 1) * 16));
      }
      *reinterpret_cast<uint2*>(outp + d) = make_uint2(packed[0], packed[1]);
    }
    __ppu_barrier_sync(kIqBarrier, 256);
    if (local_tid == 0) {
      __threadfence();
      atomicAdd(params.query_norm.event + 2, 1u);
    }
  }

  CUTLASS_DEVICE void normalize_query_row(Params const& params, char* block_smem, int M, int local_tid) {
    constexpr int kNormWorker = 4;
    constexpr int kNormBarrier = 10;
    const int row = int(blockIdx.x);
    auto& scratch =
        *reinterpret_cast<flash_query_norm::QueryNormScratch*>(block_smem + kNormWorker * sizeof(WorkerStorage));
    if (local_tid == 0) {
      // Window tiles also consume the input-ready counter. Wait for their ACK
      // before the last normalization row resets it for the next launch.
      constexpr unsigned tiles = kFp8NBlocks;
      while (*reinterpret_cast<volatile unsigned int*>(params.query_norm.event) < tiles) {
      }
      __threadfence();
    }
    __ppu_barrier_sync(kNormBarrier, 256);
    using namespace flash_query_norm;
    if constexpr (C4) {
      qnorm_quant_row_256<1024, kNormBarrier>(
          reinterpret_cast<const __nv_bfloat16*>(params.epilogue.ptr_D),
          SHAPE_N,
          params.query_norm.gamma,
          params.query_norm.eps,
          params.query_norm.payload,
          1024,
          params.query_norm.scales,
          row,
          local_tid,
          scratch);
    } else {
      qnorm_quant_1024_fast<kNormBarrier>(
          reinterpret_cast<const __nv_bfloat16*>(params.epilogue.ptr_D),
          SHAPE_N,
          params.query_norm.gamma,
          params.query_norm.eps,
          params.query_norm.payload,
          1024,
          params.query_norm.scales,
          row,
          local_tid,
          scratch);
    }
    __ppu_barrier_sync(kNormBarrier, 256);
    if (local_tid == 0) {
      const unsigned int done = atomicAdd(params.query_norm.event + 1, 1u);
      if (done == unsigned(M - 1)) {
        params.query_norm.event[0] = 0u;
        params.query_norm.event[1] = 0u;
        params.query_norm.event[2] = 0u;
      }
    }
  }

  CUTLASS_DEVICE void run_fp8_tile(
      Params const& params, char* smem_buf, int thread_idx_cta, int M, uint32_t m_block_idx, uint32_t n_local) {
    constexpr int K = SHAPE_K, L = 1;
    WorkerStorage& ss = *reinterpret_cast<WorkerStorage*>(smem_buf);

    const int tid = thread_idx_cta;

    auto blk_coord = make_coord(m_block_idx, n_local, _, 0);

    typename Fp8Mainloop::Params up = {
        params.mainloop8.ptr_A,
        params.mainloop8.dA,
        params.mainloop8.ptr_B,
        params.mainloop8.dB,
        params.mainloop8.ptr_scale_A,
        params.mainloop8.ptr_scale_B};

    auto problem_shape = ProblemShape{M, SHAPE_N_FP8, K, L};
    Fp8Mainloop mainloop(up, take<0, 3>(problem_shape));

    auto load_inputs = mainloop.load_init(
        problem_shape,
        blk_coord,
        up,
        M,
        /*offset_m=*/0,
        /*offset_b=*/0,
        params.mainloop8.ptr_A,
        params.mainloop8.ptr_B);
    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);
    auto residue_mnk = make_tuple(
        M - int(size<0>(gA)) * int(m_block_idx),
        SHAPE_N_FP8 - int(size<0>(gB)) * int(n_local),
        K - int(size<1>(gA)) * int(size<2>(gA)));

    Fp8TiledMma tiled_mma;
    Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(Fp8TileShape{}));
    clear(accumulators);

    auto k_tile_iter = cute::make_coord_iterator(0, shape<2>(gA));

    mainloop(accumulators, load_inputs, accumulators, k_tile_iter, kKTilesPerGroup8, residue_mnk, tid, smem_buf);

    {
      CollectiveEpilogue epilogue{params.epilogue, ss.tensors.epilogue};
      epilogue(
          ProblemShape{M, SHAPE_N, K, L},
          Fp8TileShape{},
          blk_coord,
          accumulators,
          tiled_mma,
          residue_mnk,
          tid,
          smem_buf);
    }
  }

  CUTLASS_DEVICE void run_bf16_tile(
      Params const& params, char* smem_buf, int thread_idx_cta, int M, uint32_t m_block_idx, uint32_t n_local) {
    constexpr int K = SHAPE_K, L = 1;
    WorkerStorage& ss = *reinterpret_cast<WorkerStorage*>(smem_buf);

    const int tid = thread_idx_cta;

    auto blk_coord_l = make_coord(m_block_idx, n_local, _, 0);
    auto ps_local = ProblemShape{M, SHAPE_N_BF16, K, L};

    Bf16Mainloop mainloop(params.mainloop16, take<0, 3>(ps_local));
    auto load_inputs = mainloop.load_init(
        ps_local,
        blk_coord_l,
        params.mainloop16,
        /*offset_m=*/0,
        /*expert_id=*/0,
        params.mainloop16.ptr_A,
        params.mainloop16.ptr_B);
    Tensor gA = get<0>(load_inputs);
    Tensor gB = get<1>(load_inputs);
    auto residue_mnk = make_tuple(
        M - int(size<0>(gA)) * int(m_block_idx),
        SHAPE_N_BF16 - int(size<0>(gB)) * int(n_local),
        K - int(size<1>(gA)) * int(size<2>(gA)));

    Bf16TiledMma tiled_mma;
    Tensor accumulators = partition_fragment_C(tiled_mma, take<0, 2>(Bf16TileShape{}));

    auto k_tile_iter = cute::make_coord_iterator(0, shape<2>(gA));
    mainloop(accumulators, load_inputs, accumulators, k_tile_iter, kKTilesPerGroup16, residue_mnk, tid, smem_buf);

    {
      auto blk_coord_g = make_coord(m_block_idx, kBf16NBase + n_local, _, 0);
      CollectiveEpilogue epilogue{params.epilogue, ss.tensors.epilogue};
      epilogue(
          ProblemShape{M, SHAPE_N, K, L},
          Bf16TileShape{},
          blk_coord_g,
          accumulators,
          tiled_mma,
          residue_mnk,
          tid,
          smem_buf);
    }
  }

 public:
  using GemmKernel = MixedProjection;
  static cudaError_t
  run(__nv_bfloat16* gmem_d,
      int shape_m,
      __nv_fp8_e4m3* a8,
      __nv_fp8_e4m3* b8,
      float* sa8,
      float* sb8,
      __nv_bfloat16* a16,
      __nv_bfloat16* b16,
      ProjectionOutputs emit,
      cudaStream_t stream,
      QueryNormParams query_norm) {
    assert(shape_m > 0 && shape_m <= BLOCK_M);
    using StrideA8 = typename Fp8Mainloop::StrideA;
    using StrideB8 = typename Fp8Mainloop::StrideB;
    using StrideA16 = typename Bf16Mainloop::StrideA;
    using StrideB16 = typename Bf16Mainloop::StrideB;
    using StrideD = cutlass::detail::TagToStrideA_t<typename GemmKernel::LayoutC>;

    StrideA8 sA8 = cutlass::make_cute_packed_stride(StrideA8{}, cute::make_shape(shape_m, SHAPE_K, 1));
    StrideB8 sB8 = cutlass::make_cute_packed_stride(StrideB8{}, cute::make_shape(SHAPE_N_FP8, SHAPE_K, 1));
    StrideA16 sA16 = cutlass::make_cute_packed_stride(StrideA16{}, cute::make_shape(shape_m, SHAPE_K, 1));
    StrideB16 sB16 = cutlass::make_cute_packed_stride(StrideB16{}, cute::make_shape(SHAPE_N_BF16, SHAPE_K, 1));

    StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(shape_m, SHAPE_N, 1));

    typename GemmKernel::Params params;
    params.problem_shape = {shape_m, SHAPE_N, SHAPE_K, 1};
    params.mainloop8 = {
        reinterpret_cast<typename Fp8Mainloop::ElementA*>(a8),
        sA8,
        reinterpret_cast<typename Fp8Mainloop::ElementB*>(b8),
        sB8,
        sa8,
        sb8};
    params.mainloop16 = {
        reinterpret_cast<typename Bf16Mainloop::ElementA*>(a16),
        sA16,
        reinterpret_cast<typename Bf16Mainloop::ElementB*>(b16),
        sB16};
    params.epilogue = {{1, 0}, nullptr, sD, reinterpret_cast<typename GemmKernel::ElementD*>(gmem_d), sD, emit};
    params.query_norm = query_norm;

    dim3 const block = GemmKernel::get_block_shape();
    dim3 const grid = GemmKernel::get_grid_shape();

    // The row fences require every producer and consumer to be resident.
    void* args[] = {&params};
    return cudaLaunchCooperativeKernel(
        (void*)cutlass::device_kernel<GemmKernel>, grid, block, args, SharedStorageSize, stream);
  }
};

}  // namespace flash_projection
