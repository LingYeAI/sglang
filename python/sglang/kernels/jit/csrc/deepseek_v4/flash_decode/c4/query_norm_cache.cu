#include "common.h"
#include "compress.cuh"
namespace sail_c4 {
using namespace flash_kv;

__global__ __launch_bounds__(128) void query_norm_cache_kernel(CompressParams main_comp, MainQueryParams q) {
  extern __shared__ char storage[];
  int id = blockIdx.x;
  if (id < int(q.batch_size))
    compressor<512>(main_comp, id, threadIdx.x, storage);
  else {
    int head = (id - int(q.batch_size)) * 4 + (threadIdx.x >> 5);
    rope::fused_q_norm_rope<__nv_bfloat16, 512, 64, int64_t, false>(q, head, storage);
  }
}

extern "C" int launch_query_norm_cache(Buffers const* b, cudaStream_t st, int rows) {
  CompressParams mc{};
  mc.aggregate = {b->main_state, b->compressed_main, b->main_ape, (compression::PlanD*)b->plan, uint32_t(rows)};
  mc.store = {
      b->compressed_main,
      b->plan,
      b->main_norm,
      (float*)b->freqs,
      (int64_t*)b->dst,
      (uint8_t*)b->main_cache,
      1e-6f,
      4,
      uint32_t(rows)};
  mc.store.out_loc_is_int32 = true;

  constexpr int Width = 8192 + 64 * 512;
  MainQueryParams mq{
      (const __nv_bfloat16*)b->query_out + 8192,
      b->query,
      (float*)b->freqs,
      b->positions,
      Width,
      64 * 512,
      uint32_t(rows),
      64,
      1e-6f};

  query_norm_cache_kernel<<<rows * 17, 128, 4096, st>>>(mc, mq);
  return int(cudaGetLastError());
}

}  // namespace sail_c4
