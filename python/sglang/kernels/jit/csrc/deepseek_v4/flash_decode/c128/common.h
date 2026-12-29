#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace sail_c128 {

struct Buffers {
  void* hidden;          // [M, 4096] bf16
  void* hidden_fp8;      // [M, 4096] fp8 e4m3
  void* hidden_scale;    // [M] fp32
  void* w_qkv;           // [1536, 4096] fp8 e4m3
  void* s_qkv;           // [1536] fp32
  void* w_compress;      // [1024, 4096] bf16
  void* gamma;           // [1024] fp32
  void* win_norm;        // [512] bf16
  void* main_ape;        // [128, 512] fp32
  void* main_norm;       // [512] fp32
  void* freqs;           // [max_pos, 64] fp32
  void* positions;       // [M] int64
  void* plan;            // [M, 4] int32: seq_len, write_loc, read_page_0, read_page_1
  void* state_rows;      // [M] int32: write_loc (plan[:, 1])
  void* dst;             // [M] int64
  void* swa_dst;         // [M] int32
  void* projection_out;  // [M, 2560] bf16
  void* win;             // [M, 512] fp32
  void* q_fp8;           // [M, 1024] fp8 e4m3
  void* q_scale;         // [M] fp32
  void* main_state;      // [pages, 128, 1024] fp32
  void* main_cache;      // [M, 1728] uint8
  void* swa_cache;       // [M, 149760] uint8
  void* event;
  void* scratch;
  void* done;
};

}  // namespace sail_c128
