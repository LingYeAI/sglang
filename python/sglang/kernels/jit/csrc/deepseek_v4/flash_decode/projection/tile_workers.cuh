#pragma once
#include <cutlass/gemm/dispatch_policy.hpp>

#include "cutlass/cutlass.h"

namespace flash_projection {
// A worker computes complete K tiles, with a disjoint shared-memory slice.
// The default schedule keeps the original whole-CTA synchronization.
template <int Workers, bool SingleTask = false>
struct TileSchedule : cutlass::gemm::KernelAiuMultistage {};
template <class Schedule>
struct TileWorkerCount {
  static constexpr int value = 1;
  static constexpr bool single_task = false;
};
template <int Workers, bool SingleTask>
struct TileWorkerCount<TileSchedule<Workers, SingleTask>> {
  static constexpr int value = Workers;
  static constexpr bool single_task = SingleTask;
};

template <class Schedule, int Threads>
CUTLASS_DEVICE void sync_tile_workers() {
  if constexpr (TileWorkerCount<Schedule>::value > 1) {
    // The annotation is required for scalar address/barrier lowering on PPU.
    int worker = __shfl_sync(0xffffffff, int(threadIdx.x) / Threads, 0);
    __ppu_barrier_sync(worker, Threads);
  } else {
    __syncthreads();
  }
}
}  // namespace flash_projection
