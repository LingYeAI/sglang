#pragma once
#include "../projection/query_norm_quant.cuh"
#include "../rope_cache.cuh"
#include "kv_store.cuh"
namespace flash_kv {
using MainQueryParams = rope::FusedQNormRopeParams;
using IndexQueryParams = rope::FusedQIndexerRopeHadamardFp4QuantParams;
using WindowParams = rope::FusedKNormRopeFlashMLAParams;
struct CompressParams {
  compression::Compress4DecodeParams aggregate;
  cache_store::FusedNormRopeStoreParams store;
};

// The input projection has already written the current state. Emit KV only at a C4 boundary.
// A missing previous page is valid for the first four tokens.
template <int HeadDim>
__device__ __forceinline__ void compressor(CompressParams const& p, int row, int tid, char* smem) {
  using Trait = compression::C4Trait<HeadDim>;
  const auto& a = p.aggregate;
  const auto plan = a.plan_d[row];
  if (plan.seq_len <= 0 || plan.seq_len % 4 || plan.read_page_1 < 0 || (plan.seq_len > 4 && plan.read_page_0 < 0))
    return;
  if (tid < Trait::kNumSplit * 32) {
    int offset = (tid >> 5) * 128;
    auto buf = static_cast<const float*>(a.kv_buffer) + offset;
    auto curr = buf + int64_t(plan.read_page_1) * Trait::kPageElementSize;
    auto prev = plan.seq_len > 4 ? buf + int64_t(plan.read_page_0) * Trait::kPageElementSize : nullptr;
    auto dst = static_cast<float*>(a.kv_output) + int64_t(row) * HeadDim + offset;
    compression::c4_forward<Trait>(prev, curr, dst, static_cast<const float*>(a.score_bias) + offset, plan.seq_len > 4);
  }
  __syncthreads();
  if constexpr (HeadDim == 128) {
    if (tid < 32)
      cache_store::fused_norm_rope_indexer_fp4<float, cache_store::ForwardMode::CompressDecode, 6, false>(p.store, row);
  } else {
    static_assert(HeadDim == 512);
    geometry::store512_128(p.store, row, tid, smem);
  }
}

}  // namespace flash_kv
