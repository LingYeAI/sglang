#include "common.h"
#include "compress.cuh"
#include "query_gemm.cuh"

namespace flash_query {
using namespace flash_kv;

constexpr int Width = 40960, Rank = 1024;
struct Params {
  IndexQueryParams index_q;
  CompressParams index_comp;
  WindowParams window;
};
inline Params pack(sail_c4::Buffers const& b, uint32_t rows) {
  Params p{};
  p.index_q.q_input = b.query_out;
  p.index_q.q_fp4 = b.iq_fp4;
  p.index_q.q_sf = (int32_t*)b.iq_scale;
  p.index_q.weights_out = (float*)b.weights;
  p.index_q.freqs_cis = (float*)b.freqs;
  p.index_q.positions = b.positions;
  p.index_q.batch_size = rows;
  p.index_q.num_heads = 64;
  p.index_q.q_input_stride_batch = Width;
  p.index_q.weights_pre_scaled = true;
  p.index_comp.aggregate = {b.index_state, b.compressed_index, b.index_ape, (compression::PlanD*)b.plan, rows};
  p.index_comp.store = {
      b.compressed_index,
      b.plan,
      b.index_norm,
      (float*)b.freqs,
      (int64_t*)b.dst,
      (uint8_t*)b.index_cache,
      1e-6f,
      4,
      rows};
  p.index_comp.store.out_loc_is_int32 = true;
  p.window.kv = b.win;
  p.window.kv_weight = b.win_norm;
  p.window.freqs_cis = (float*)b.freqs;
  p.window.positions = b.positions;
  p.window.out_loc = (int32_t*)b.swa_dst;
  p.window.kvcache = (uint8_t*)b.swa_cache;
  p.window.kv_stride_batch = 512;
  p.window.batch_size = rows;
  p.window.eps = 1e-6f;
  p.window.input_is_fp32 = true;
  p.window.weight_is_fp32 = true;
  return p;
}
}  // namespace flash_query

namespace sail_c4 {

using QueryGemm = flash_query::gemm::QueryTile<flash_query::Width, flash_query::Rank, 16, 128, 128, 3, 16, 16>;
constexpr int kIdxSharedBytes = QueryGemm::SharedStorageSize;

__global__ __launch_bounds__(256, 2) void index_query_kernel(
    QueryGemm::Params idx_p, flash_query::IndexQueryParams iq_p, flash_query::CompressParams idx_comp) {
  extern __shared__ char storage[];
  int id = blockIdx.x;
  if (id < int(iq_p.batch_size)) {
    flash_query::compressor<128>(idx_comp, id, threadIdx.x, storage);
  } else {
    int b = id - int(iq_p.batch_size);
    QueryGemm::template run<true, true>(idx_p, 0, b, flash_query::gemm::Family::Index, storage);
    for (int row = threadIdx.x >> 5; row < int(iq_p.batch_size); row += 8) {
      flash_query::rope::
          fused_q_indexer_rope_hadamard_fp4_quant<__nv_bfloat16, int64_t, false, 64, true, true, QueryGemm::kN>(
              iq_p, row * 64 + b, reinterpret_cast<__nv_bfloat16 const*>(storage), 0, 0);
    }
    __syncthreads();
  }
}

constexpr int kMainWorkers = 39;
constexpr int kMainSharedBytes = QueryGemm::SharedStorageSize;

__global__ __launch_bounds__(256, 1) void main_query_kernel(QueryGemm::Params main_p, flash_query::WindowParams win_p) {
  extern __shared__ char storage[];
  const int id = blockIdx.x;
  for (int t = id; t < 256; t += kMainWorkers) {
    QueryGemm::run(main_p, 0, t, flash_query::gemm::Family::Main, storage);
  }
  if (id >= kMainWorkers - int(win_p.batch_size)) {
    flash_query::rope::fused_k_norm_rope_flashmla<__nv_bfloat16, 512, 64, int64_t, 8, false>(
        win_p, id - (kMainWorkers - int(win_p.batch_size)), storage);
  }
}

extern "C" int init_query() {
  auto e = cudaFuncSetAttribute(index_query_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kIdxSharedBytes);
  if (e != cudaSuccess) return int(e);
  e = cudaFuncSetAttribute(main_query_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMainSharedBytes);
  return int(e);
}

extern "C" int launch_index_query(Buffers const* b, cudaStream_t st, int rows) {
  auto p = flash_query::pack(*b, rows);
  auto idx_p = QueryGemm::make_params(
      rows, b->q_fp8, b->w_query, (float*)b->q_scale, (float*)b->s_query, b->query_out, flash_query::Width);
  index_query_kernel<<<64 + rows, 256, kIdxSharedBytes, st>>>(idx_p, p.index_q, p.index_comp);
  return int(cudaGetLastError());
}

extern "C" int launch_main_query(Buffers const* b, cudaStream_t st, int rows) {
  auto p = flash_query::pack(*b, rows);
  auto main_p = QueryGemm::make_params(
      rows, b->q_fp8, b->w_query, (float*)b->q_scale, (float*)b->s_query, b->query_out, flash_query::Width);
  main_query_kernel<<<kMainWorkers, 256, kMainSharedBytes, st>>>(main_p, p.window);
  return int(cudaGetLastError());
}

}  // namespace sail_c4
