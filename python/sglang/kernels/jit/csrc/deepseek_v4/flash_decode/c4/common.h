#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace sail_c4 {

struct Buffers {
  void* hidden;
  void* w_qkv;
  void* s_qkv;
  void* w_compress;
  void* w_query;
  void* s_query;
  void* gamma;
  void* win_norm;
  void* index_norm;
  void* main_norm;
  void* main_ape;
  void* index_ape;
  void* freqs;
  void* positions;
  void* plan;
  void* state_rows;
  void* dst;
  void* swa_dst;
  void* hidden_fp8;
  void* hidden_scale;
  void* projection_out;
  void* win;
  void* weights;
  void* main_state;
  void* index_state;
  void* q_fp8;
  void* q_scale;
  void* query_out;
  void* iq_fp4;
  void* iq_scale;
  void* query;
  void* index_cache;
  void* main_cache;
  void* swa_cache;
  void* compressed_main;
  void* compressed_index;
  void* event;
};

struct TopKArgs {
  void* scores;
  void* lens;
  void* table;
  void* topk_out;
  void* hist;
  void* epochs;
  void* tie_buf;
  void* meta;
  int score_stride;
  int table_stride;
};

}  // namespace sail_c4
