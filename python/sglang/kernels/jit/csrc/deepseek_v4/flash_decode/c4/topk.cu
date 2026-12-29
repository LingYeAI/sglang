#include "common.h"
#include <cstdint>
#include <cuda_bf16.h>

namespace sail_c4 {

constexpr uint32_t kWorkers = 39;  // 1 resident CTA per CU on 39-CU PPU
constexpr uint32_t kThreads = 512;
constexpr uint32_t kBinBits = 11;
constexpr uint32_t kBins = 1u << kBinBits;
constexpr uint32_t kShift = 16u - kBinBits;
constexpr uint32_t kSubBins = 1u << kShift;
constexpr uint32_t kTopK = 512;
constexpr uint32_t kMaxTieBuf = 4096;
__device__ __forceinline__ uint16_t bf16_to_key(uint16_t b) {
  uint16_t abs_b = b & 0x7fffu;
  int16_t s = static_cast<int16_t>(b);
  uint16_t k = b ^ (static_cast<uint16_t>(s >> 15) | 0x8000u);
  return (abs_b > 0x7f80u) ? 0u : k;
}

__device__ __forceinline__ uint32_t split_u(uint32_t w, uint32_t total, uint32_t workers) {
  return w * (total / workers) + min(w, total % workers);
}

__device__ __forceinline__ int32_t map_phys(const int32_t* __restrict__ table_q, uint32_t idx) {
  return table_q[idx >> 6] * 64 + int32_t(idx & 63u);
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t ld_acquire_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

template <uint32_t Rows>
__global__ __launch_bounds__(512, 1) void topk_coop_11b(
    const __nv_bfloat16* __restrict__ scores,
    const uint32_t* __restrict__ lens,
    const int32_t* __restrict__ table,
    int32_t* __restrict__ topk_out,
    uint32_t* __restrict__ global_hist,
    uint32_t* __restrict__ epochs,
    uint64_t* __restrict__ tie_buf,
    uint32_t* __restrict__ meta,
    int score_stride,
    int table_stride) {
  union SharedScratch {
    uint32_t hist[kBins];
    uint64_t eq_packed[1024];
  };
  __shared__ SharedScratch s_u;
  __shared__ uint32_t s_out_idx[kTopK];
  __shared__ uint32_t s_warp_sum[32];
  __shared__ uint32_t s_sub_hist[kSubBins];
  __shared__ uint32_t s_q, s_rank, s_ncta, s_len;
  __shared__ uint32_t s_cutoff, s_above, s_eq_ok, s_expected, s_cnt, s_eq_cnt, s_base, s_eq_base;
  __shared__ uint32_t s_sub_cutoff, s_sub_above;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5u;
  const uint32_t bid = blockIdx.x;
  const uint32_t epoch = epochs[bid];
  const uint32_t bank = epoch & 1u;
  const uint32_t next = bank ^ 1u;

  if (tid == 0u) {
    uint32_t n_cta[Rows];
    uint32_t l_arr[Rows];
    uint32_t total_long = 0u;
#pragma unroll
    for (int q = 0; q < Rows; ++q) {
      uint32_t l = lens[q];
      l_arr[q] = l;
      n_cta[q] = 1u;
      if (l > kTopK) total_long += l;
    }
    if (total_long > 0u) {
      uint32_t extra_pool = kWorkers - Rows;
      uint32_t used = 0u;
      uint32_t rem[Rows];
#pragma unroll
      for (int q = 0; q < Rows; ++q) {
        if (l_arr[q] > kTopK) {
          uint32_t prod = extra_pool * l_arr[q];
          uint32_t ex = prod / total_long;
          n_cta[q] += ex;
          used += ex;
          rem[q] = prod % total_long;
        } else {
          rem[q] = 0u;
        }
      }
      uint32_t left = extra_pool - used;
      for (uint32_t step = 0; step < left; ++step) {
        int best_q = -1;
        uint32_t best_r = 0u;
#pragma unroll
        for (int q = 0; q < Rows; ++q) {
          if (l_arr[q] > kTopK && (best_q < 0 || rem[q] > best_r)) {
            best_q = q;
            best_r = rem[q];
          }
        }
        if (best_q >= 0) {
          n_cta[best_q] += 1u;
          rem[best_q] = 0u;
        }
      }
    }
    uint32_t acc = 0u;
    s_q = 0u;
    s_rank = 0u;
    s_ncta = 0u;
    s_len = 0u;
#pragma unroll
    for (int q = 0; q < Rows; ++q) {
      if (bid >= acc && bid < acc + n_cta[q]) {
        s_q = uint32_t(q);
        s_rank = bid - acc;
        s_ncta = n_cta[q];
        s_len = l_arr[q];
        break;
      }
      acc += n_cta[q];
    }
  }
  reinterpret_cast<uint4*>(s_u.hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();

  const uint32_t q = s_q;
  const uint32_t local_rank = s_rank;
  const uint32_t n_cta_q = s_ncta;
  const uint32_t len = s_len;

  if (n_cta_q == 0u) {
    if (tid == 0u) epochs[bid] = epoch + 1u;
    return;
  }

  auto* signal_hi = reinterpret_cast<uint64_t*>(meta);
  uint32_t* done_hi = meta + 2 * Rows;
  uint32_t* done_eq = done_hi + 2 * Rows;
  uint32_t* cnt_gt = done_eq + 2 * Rows;
  uint32_t* cnt_eq = cnt_gt + 2 * Rows;

  uint32_t* hist_q = global_hist + (uint64_t(bank) * Rows + q) * kBins;

  if (local_rank == 0u) {
    uint4* nh4 = reinterpret_cast<uint4*>(global_hist + (uint64_t(next) * Rows + q) * kBins);
    nh4[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0u) {
      done_hi[next * Rows + q] = 0u;
      done_eq[next * Rows + q] = 0u;
      cnt_gt[next * Rows + q] = 0u;
      cnt_eq[next * Rows + q] = 0u;
    }
  }

  const int32_t* table_q = table + uint64_t(q) * table_stride;
  int32_t* out_q = topk_out + uint64_t(q) * kTopK;

  if (len <= kTopK) {
    if (local_rank == 0u) {
      out_q[tid] = (tid < len) ? map_phys(table_q, tid) : -1;
    }
    if (tid == 0u) epochs[bid] = epoch + 1u;
    return;
  }

  const uint32_t n_vec = (len + 7u) >> 3u;
  const uint32_t v_start = split_u(local_rank, n_vec, n_cta_q);
  const uint32_t v_end = split_u(local_rank + 1u, n_vec, n_cta_q);
  const uint32_t tok_start = v_start << 3u;
  const uint32_t tok_end = min(len, v_end << 3u);
  const __nv_bfloat16* row = scores + uint64_t(q) * score_stride;

  const bool use_reg = (tok_end - tok_start) <= (kThreads * 8u);
  uint16_t reg_k[8];
  uint8_t n_valid = 0u;

  if (use_reg) {
    uint32_t base_i = tok_start + tid * 8u;
    if (base_i + 8u <= tok_end) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + base_i);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint16_t k0 = bf16_to_key(uint16_t(w[p] & 0xffffu));
        uint16_t k1 = bf16_to_key(uint16_t(w[p] >> 16));
        reg_k[p * 2] = k0;
        reg_k[p * 2 + 1] = k1;
        atomicAdd(&s_u.hist[k0 >> kShift], 1u);
        atomicAdd(&s_u.hist[k1 >> kShift], 1u);
      }
      n_valid = 8u;
    } else if (base_i < tok_end) {
      uint8_t cnt = 0u;
      for (uint32_t e = 0; e < 8u && base_i + e < tok_end; ++e) {
        uint16_t k = bf16_to_key(*reinterpret_cast<const uint16_t*>(row + base_i + e));
        reg_k[e] = k;
        atomicAdd(&s_u.hist[k >> kShift], 1u);
        ++cnt;
      }
      n_valid = cnt;
    }
  } else {
    for (uint32_t i = tok_start + tid * 8u; i < tok_end; i += kThreads * 8u) {
      if (i + 8u <= tok_end) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + i);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint16_t k0 = bf16_to_key(uint16_t(w[p] & 0xffffu));
          uint16_t k1 = bf16_to_key(uint16_t(w[p] >> 16));
          atomicAdd(&s_u.hist[k0 >> kShift], 1u);
          atomicAdd(&s_u.hist[k1 >> kShift], 1u);
        }
      } else {
        for (uint32_t e = 0; e < 8u && i + e < tok_end; ++e) {
          uint16_t k = bf16_to_key(*reinterpret_cast<const uint16_t*>(row + i + e));
          atomicAdd(&s_u.hist[k >> kShift], 1u);
        }
      }
    }
  }
  __syncthreads();

// Flush 2048 bins -> global_hist (4 bins per thread)
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t bin = tid + uint32_t(m) * kThreads;
    uint32_t c = s_u.hist[bin];
    if (c) atomicAdd(hist_q + bin, c);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0u && n_cta_q > 1u) atomicAdd(&done_hi[bank * Rows + q], 1u);

  // Phase 2: Leader CTA scans 2048 bins descending -> single broadcast per row
  const uint64_t target_tag = uint64_t(epoch + 1u) << 32;
  if (local_rank == 0u) {
    if (tid == 0u && n_cta_q > 1u) {
      while (ld_acquire_u32(&done_hi[bank * Rows + q]) < n_cta_q) {
      }
    }
    __syncthreads();

    uint32_t lc[4];
    uint32_t lsum = 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint32_t c = hist_q[(kBins - 1u) - (tid * 4u + uint32_t(m))];
      lc[m] = c;
      lsum += c;
    }
    uint32_t w_inc = lsum;
#pragma unroll
    for (uint32_t off = 1; off < 32; off <<= 1) {
      uint32_t n = __shfl_up_sync(0xffffffffu, w_inc, off);
      if (lane >= off) w_inc += n;
    }
    if (lane == 31u) s_warp_sum[warp] = w_inc;
    __syncthreads();

    if (warp == 0u) {
      uint32_t v = (lane < 16u) ? s_warp_sum[lane] : 0u;
      uint32_t bi = v;
#pragma unroll
      for (uint32_t off = 1; off < 16; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, bi, off);
        if (lane >= off) bi += n;
      }
      if (lane < 16u) s_warp_sum[16u + lane] = bi - v;
    }
    __syncthreads();

    uint32_t cur = s_warp_sum[16u + warp] + (w_inc - lsum);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint32_t cnt = lc[m];
      uint32_t nxt = cur + cnt;
      if (cur < kTopK && nxt >= kTopK) {
        uint32_t cut = (kBins - 1u) - (tid * 4u + uint32_t(m));
        uint32_t eq_ok = (cnt <= kMaxTieBuf) ? 1u : 0u;
        s_cutoff = cut;
        s_above = cur;
        s_eq_ok = eq_ok;
        s_expected = cnt;
        if (n_cta_q > 1u) {
          st_release_u64(signal_hi + q, target_tag | (uint64_t(eq_ok) << 31) | (uint64_t(cut) << 16) | uint64_t(cur));
        }
      }
      cur = nxt;
    }
  } else {
    if (tid == 0u) {
      uint64_t v = 0u;
      do {
        v = ld_acquire_u64(signal_hi + q);
      } while ((v & 0xffffffff00000000ULL) != target_tag);
      s_eq_ok = uint32_t((v >> 31) & 1u);
      s_cutoff = uint32_t((v >> 16) & 0x7ffu);
      s_above = uint32_t(v & 0xffffu);
    }
  }
  if (tid == 0u) {
    s_cnt = 0u;
    s_eq_cnt = 0u;
  }
  __syncthreads();

  const uint32_t cutoff = s_cutoff;
  const uint32_t above = s_above;
  const bool collect_eq = (s_eq_ok != 0u);

  // Phase 3: Single pass emit (gt -> topk_out, eq -> tie_buf)
  if (use_reg) {
    uint32_t base_i = tok_start + tid * 8u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      if (uint8_t(p) < n_valid) {
        uint16_t k = reg_k[p];
        uint32_t b = uint32_t(k) >> kShift;
        if (b > cutoff) {
          uint32_t pos = atomicAdd(&s_cnt, 1u);
          if (pos < kTopK) s_out_idx[pos] = base_i + uint32_t(p);
        } else if (collect_eq && b == cutoff) {
          uint32_t pos = atomicAdd(&s_eq_cnt, 1u);
          if (pos < 1024u) {
            s_u.eq_packed[pos] = (uint64_t(k & (kSubBins - 1u)) << 32) | uint64_t(base_i + uint32_t(p));
          }
        }
      }
    }
  } else {
    for (uint32_t i = tok_start + tid * 8u; i < tok_end; i += kThreads * 8u) {
      if (i + 8u <= tok_end) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + i);
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          uint16_t k0 = bf16_to_key(uint16_t(w[p] & 0xffffu));
          uint32_t b0 = uint32_t(k0) >> kShift;
          if (b0 > cutoff) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < kTopK) s_out_idx[pos] = i + uint32_t(p * 2);
          } else if (collect_eq && b0 == cutoff) {
            uint32_t pos = atomicAdd(&s_eq_cnt, 1u);
            if (pos < 1024u)
              s_u.eq_packed[pos] = (uint64_t(k0 & (kSubBins - 1u)) << 32) | uint64_t(i + uint32_t(p * 2));
          }
          uint16_t k1 = bf16_to_key(uint16_t(w[p] >> 16));
          uint32_t b1 = uint32_t(k1) >> kShift;
          if (b1 > cutoff) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < kTopK) s_out_idx[pos] = i + uint32_t(p * 2 + 1);
          } else if (collect_eq && b1 == cutoff) {
            uint32_t pos = atomicAdd(&s_eq_cnt, 1u);
            if (pos < 1024u)
              s_u.eq_packed[pos] = (uint64_t(k1 & (kSubBins - 1u)) << 32) | uint64_t(i + uint32_t(p * 2 + 1));
          }
        }
      } else {
        for (uint32_t e = 0; e < 8u && i + e < tok_end; ++e) {
          uint16_t k = bf16_to_key(*reinterpret_cast<const uint16_t*>(row + i + e));
          uint32_t b = uint32_t(k) >> kShift;
          if (b > cutoff) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < kTopK) s_out_idx[pos] = i + e;
          } else if (collect_eq && b == cutoff) {
            uint32_t pos = atomicAdd(&s_eq_cnt, 1u);
            if (pos < 1024u) s_u.eq_packed[pos] = (uint64_t(k & (kSubBins - 1u)) << 32) | uint64_t(i + e);
          }
        }
      }
    }
  }
  __syncthreads();

  const uint32_t gt_n = min(s_cnt, kTopK);
  const uint32_t eq_n = collect_eq ? min(s_eq_cnt, 1024u) : 0u;
  if (tid == 0u) {
    s_base = (gt_n > 0u) ? atomicAdd(&cnt_gt[bank * Rows + q], gt_n) : 0u;
    s_eq_base = (eq_n > 0u) ? atomicAdd(&cnt_eq[bank * Rows + q], eq_n) : 0u;
  }
  __syncthreads();

  if (tid < gt_n && s_base + tid < kTopK) {
    out_q[s_base + tid] = map_phys(table_q, s_out_idx[tid]);
  }
  uint64_t* tie_q = tie_buf + uint64_t(q) * kMaxTieBuf;
  for (uint32_t i = tid; i < eq_n; i += kThreads) {
    if (s_eq_base + i < kMaxTieBuf) tie_q[s_eq_base + i] = s_u.eq_packed[i];
  }
  if (collect_eq && n_cta_q > 1u) {
    __threadfence();
    __syncthreads();
    if (tid == 0u) atomicAdd(&done_eq[bank * Rows + q], 1u);
  }

  if (local_rank != 0u) {
    if (tid == 0u) epochs[bid] = epoch + 1u;
    return;
  }

  // Phase 4: Leader CTA finalizes remaining need = 512 - above items via 32-subbin scan
  const uint32_t need = kTopK - above;
  if (need > 0u) {
    if (tid < kSubBins) s_sub_hist[tid] = 0u;
    if (tid == 0u) {
      s_cnt = 0u;
      s_eq_cnt = 0u;
      s_sub_cutoff = 0u;
      s_sub_above = 0u;
      if (collect_eq && n_cta_q > 1u) {
        while (ld_acquire_u32(&done_eq[bank * Rows + q]) < n_cta_q) {
        }
      }
    }
    __syncthreads();

    // A single CTA can exceed its 1024-entry buffer even if the row fits
    // globally. Only refine from the buffer when the full bin was collected.
    const uint32_t tot_eq = cnt_eq[bank * Rows + q];
    if (collect_eq && tot_eq == s_expected) {
      uint64_t reg_eq[8];
      uint32_t n_reg = 0u;
      for (uint32_t k = 0; k < 8u; ++k) {
        uint32_t idx = tid + k * kThreads;
        if (idx < tot_eq) {
          uint64_t v = tie_q[idx];
          reg_eq[k] = v;
          atomicAdd(&s_sub_hist[uint32_t(v >> 32)], 1u);
          n_reg = k + 1u;
        }
      }
      __syncthreads();

      if (tid < kSubBins) {
        uint32_t c = s_sub_hist[kSubBins - 1u - tid];
        uint32_t inc = c;
#pragma unroll
        for (uint32_t off = 1; off < kSubBins; off <<= 1) {
          uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
          if (tid >= off) inc += n;
        }
        uint32_t exc = inc - c;
        if (exc < need && inc >= need) {
          s_sub_cutoff = (kSubBins - 1u) - tid;
          s_sub_above = exc;
        }
      }
      __syncthreads();

      const uint32_t sub_cut = s_sub_cutoff;
      const uint32_t sub_abv = s_sub_above;
      const uint32_t rem = need - sub_abv;
      for (uint32_t k = 0; k < n_reg; ++k) {
        uint64_t v = reg_eq[k];
        uint32_t sub = uint32_t(v >> 32);
        uint32_t tok = uint32_t(v & 0xffffffffu);
        if (sub > sub_cut) {
          uint32_t pos = atomicAdd(&s_cnt, 1u);
          if (pos < sub_abv) out_q[above + pos] = map_phys(table_q, tok);
        } else if (sub == sub_cut) {
          uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
          if (slot < rem) out_q[above + sub_abv + slot] = map_phys(table_q, tok);
        }
      }
    } else {
      // Rescan the complete row when either buffer was too small.
      for (uint32_t i = tid; i < len; i += kThreads) {
        uint16_t k = bf16_to_key(*reinterpret_cast<const uint16_t*>(row + i));
        if ((uint32_t(k) >> kShift) == cutoff) {
          atomicAdd(&s_sub_hist[k & (kSubBins - 1u)], 1u);
        }
      }
      __syncthreads();
      if (tid < kSubBins) {
        uint32_t c = s_sub_hist[kSubBins - 1u - tid];
        uint32_t inc = c;
#pragma unroll
        for (uint32_t off = 1; off < kSubBins; off <<= 1) {
          uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
          if (tid >= off) inc += n;
        }
        uint32_t exc = inc - c;
        if (exc < need && inc >= need) {
          s_sub_cutoff = (kSubBins - 1u) - tid;
          s_sub_above = exc;
        }
      }
      __syncthreads();
      const uint32_t sub_cut = s_sub_cutoff;
      const uint32_t sub_abv = s_sub_above;
      const uint32_t rem = need - sub_abv;
      for (uint32_t i = tid; i < len; i += kThreads) {
        uint16_t k = bf16_to_key(*reinterpret_cast<const uint16_t*>(row + i));
        if ((uint32_t(k) >> kShift) == cutoff) {
          uint32_t sub = k & (kSubBins - 1u);
          if (sub > sub_cut) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < sub_abv) out_q[above + pos] = map_phys(table_q, i);
          } else if (sub == sub_cut) {
            uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
            if (slot < rem) out_q[above + sub_abv + slot] = map_phys(table_q, i);
          }
        }
      }
    }
  }

  if (tid == 0u) epochs[bid] = epoch + 1u;
}

extern "C" int topk_launch(TopKArgs const* sa, cudaStream_t st, int rows) {
  auto scores = static_cast<const __nv_bfloat16*>(sa->scores);
  auto lens = static_cast<const uint32_t*>(sa->lens);
  auto table = static_cast<const int32_t*>(sa->table);
  auto topk_out = static_cast<int32_t*>(sa->topk_out);
  auto global_hist = static_cast<uint32_t*>(sa->hist);
  auto epochs = static_cast<uint32_t*>(sa->epochs);
  auto tie_buf = static_cast<uint64_t*>(sa->tie_buf);
  auto meta = static_cast<uint32_t*>(sa->meta);

  // Cross-CTA histogram waits require the whole grid to be resident.
  auto score_stride = sa->score_stride;
  auto table_stride = sa->table_stride;
  void* args[] = {
      &scores, &lens, &table, &topk_out, &global_hist, &epochs, &tie_buf, &meta, &score_stride, &table_stride};
  auto launch = [&]<uint32_t Rows>() {
    return int(cudaLaunchCooperativeKernel((void*)topk_coop_11b<Rows>, dim3(kWorkers), dim3(kThreads), args, 0, st));
  };
  switch (rows) {
    case 1:
      return launch.operator()<1>();
    case 2:
      return launch.operator()<2>();
    case 4:
      return launch.operator()<4>();
    case 8:
      return launch.operator()<8>();
    case 16:
      return launch.operator()<16>();
    default:
      return int(cudaErrorInvalidValue);
  }
}

}  // namespace sail_c4
