#include "mhc_common.cuh"

__global__ __launch_bounds__(256, 8) void mhc_post_split_k(
    const float* __restrict__ prev_comb,
    const nv_bfloat16* __restrict__ prev_res,
    const float* __restrict__ prev_post,
    const nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ pre_fn,
    float* __restrict__ ws_u25,
    nv_bfloat16* __restrict__ cur_res_out) {
  const int tok = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h_lane = split * 128 + lane * 4;
  __shared__ float4 cur_s[4][32];

  float sq_acc = 0.0f;
  if (wid == 0) {
    float pt[4];
    float ct[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      pt[j] = __ldg(prev_post + tok * 4 + j);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        ct[k][j] = __ldg(prev_comb + tok * 16 + k * 4 + j);
    }
    uint2 xu = __ldg(reinterpret_cast<const uint2*>(x_in + tok * 4096 + h_lane));
    uint2 r0u = __ldg(reinterpret_cast<const uint2*>(prev_res + (tok * 4 + 0) * 4096 + h_lane));
    uint2 r1u = __ldg(reinterpret_cast<const uint2*>(prev_res + (tok * 4 + 1) * 4096 + h_lane));
    uint2 r2u = __ldg(reinterpret_cast<const uint2*>(prev_res + (tok * 4 + 2) * 4096 + h_lane));
    uint2 r3u = __ldg(reinterpret_cast<const uint2*>(prev_res + (tok * 4 + 3) * 4096 + h_lane));
    const nv_bfloat162* x2 = reinterpret_cast<const nv_bfloat162*>(&xu);
    const nv_bfloat162* b0 = reinterpret_cast<const nv_bfloat162*>(&r0u);
    const nv_bfloat162* b1 = reinterpret_cast<const nv_bfloat162*>(&r1u);
    const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&r2u);
    const nv_bfloat162* b3 = reinterpret_cast<const nv_bfloat162*>(&r3u);

    float2 xf0 = __bfloat1622float2(x2[0]), xf1 = __bfloat1622float2(x2[1]);
    float2 f00 = __bfloat1622float2(b0[0]), f01 = __bfloat1622float2(b0[1]);
    float2 f10 = __bfloat1622float2(b1[0]), f11 = __bfloat1622float2(b1[1]);
    float2 f20 = __bfloat1622float2(b2[0]), f21 = __bfloat1622float2(b2[1]);
    float2 f30 = __bfloat1622float2(b3[0]), f31 = __bfloat1622float2(b3[1]);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 v0, v1;
      v0.x = pt[j] * xf0.x + ct[0][j] * f00.x + ct[1][j] * f10.x + ct[2][j] * f20.x + ct[3][j] * f30.x;
      v0.y = pt[j] * xf0.y + ct[0][j] * f00.y + ct[1][j] * f10.y + ct[2][j] * f20.y + ct[3][j] * f30.y;
      v1.x = pt[j] * xf1.x + ct[0][j] * f01.x + ct[1][j] * f11.x + ct[2][j] * f21.x + ct[3][j] * f31.x;
      v1.y = pt[j] * xf1.y + ct[0][j] * f01.y + ct[1][j] * f11.y + ct[2][j] * f21.y + ct[3][j] * f31.y;
      nv_bfloat162 ob0 = __float22bfloat162_rn(v0);
      nv_bfloat162 ob1 = __float22bfloat162_rn(v1);
      uint2 out_u;
      reinterpret_cast<nv_bfloat162*>(&out_u)[0] = ob0;
      reinterpret_cast<nv_bfloat162*>(&out_u)[1] = ob1;
      *reinterpret_cast<uint2*>(cur_res_out + (tok * 4 + j) * 4096 + h_lane) = out_u;
      float2 rv0 = __bfloat1622float2(ob0);
      float2 rv1 = __bfloat1622float2(ob1);
      cur_s[j][lane] = make_float4(rv0.x, rv0.y, rv1.x, rv1.y);
      sq_acc += rv0.x * rv0.x + rv0.y * rv0.y + rv1.x * rv1.x + rv1.y * rv1.y;
    }
  }
  sq_acc = warp_reduce_sum_xor(sq_acc);
  if (wid == 0 && lane == 0) ws_u25[(tok * 25 + 24) * 32 + split] = sq_acc;
  __syncthreads();

  float4 c0 = cur_s[0][lane];
  float4 c1 = cur_s[1][lane];
  float4 c2 = cur_s[2][lane];
  float4 c3 = cur_s[3][lane];

  const int col_base = wid * 3;
  float acc[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float* fn_ptr = pre_fn + (col_base + c) * 16384 + h_lane;
    float4 w0 = __ldg(reinterpret_cast<const float4*>(fn_ptr + 0 * 4096));
    float4 w1 = __ldg(reinterpret_cast<const float4*>(fn_ptr + 1 * 4096));
    float4 w2 = __ldg(reinterpret_cast<const float4*>(fn_ptr + 2 * 4096));
    float4 w3 = __ldg(reinterpret_cast<const float4*>(fn_ptr + 3 * 4096));
    acc[c] = (w0.x * c0.x + w0.y * c0.y + w0.z * c0.z + w0.w * c0.w) +
             (w1.x * c1.x + w1.y * c1.y + w1.z * c1.z + w1.w * c1.w) +
             (w2.x * c2.x + w2.y * c2.y + w2.z * c2.z + w2.w * c2.w) +
             (w3.x * c3.x + w3.y * c3.y + w3.z * c3.z + w3.w * c3.w);
  }
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float v = warp_reduce_sum_xor(acc[c]);
    if (lane == 0) ws_u25[(tok * 25 + col_base + c) * 32 + split] = v;
  }
}

__global__ __launch_bounds__(512) void mhc_pre_norm(
    const float* __restrict__ ws_u25,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    const nv_bfloat16* __restrict__ cur_res,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    nv_bfloat16* __restrict__ layer_out,
    const nv_bfloat16* __restrict__ gamma) {
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const bool is_sink = blockIdx.y != 0;

  __shared__ float mixes_s[25];
  __shared__ float pre_s[4];
  __shared__ float sq_warp[16];

  const int r1 = is_sink ? (4 + wid) : (wid & 3);
  const int r2 = is_sink ? ((wid < 5) ? (20 + wid) : 24) : 24;
  const float* base_tok = ws_u25 + tok * 25 * 32;
  float s1 = warp_reduce_sum_xor(base_tok[r1 * 32 + lane]);
  float s2 = warp_reduce_sum_xor(base_tok[r2 * 32 + lane]);
  if (lane == 0) {
    if (is_sink) {
      mixes_s[r1] = s1;
      if (wid < 5) mixes_s[r2] = s2;
    } else if (wid < 4) {
      float rms = rsqrtf(s2 * (1.0f / 16384.0f) + 1e-6f);
      pre_s[wid] = fast_sigmoid(s1 * rms * __ldg(hc_scale + 0) + __ldg(hc_base + wid)) + 1e-6f;
    }
  }
  __syncthreads();

  if (is_sink) {
    if (wid == 0) {
      const float rms = rsqrtf(mixes_s[24] * (1.0f / 16384.0f) + 1e-6f);
      if (lane < 4) {
        const float scale1_eff = rms * __ldg(hc_scale + 1);
        post_out[tok * 4 + lane] = fast_sigmoid(mixes_s[lane + 4] * scale1_eff + __ldg(hc_base + lane + 4)) * 2.0f;
      }
      const float scale2_eff = rms * __ldg(hc_scale + 2);
      sinkhorn_4x4_warp16_fast(comb_out + tok * 16, mixes_s, scale2_eff, hc_base, 1e-6f);
    }
    return;
  }

  const float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
  const nv_bfloat16* r_base = cur_res + tok * 4 * 4096;
  const int off = tid * 8;
  uint4 v0 = __ldcs(reinterpret_cast<const uint4*>(r_base + 0 * 4096 + off));
  uint4 v1 = __ldcs(reinterpret_cast<const uint4*>(r_base + 1 * 4096 + off));
  uint4 v2 = __ldcs(reinterpret_cast<const uint4*>(r_base + 2 * 4096 + off));
  uint4 v3 = __ldcs(reinterpret_cast<const uint4*>(r_base + 3 * 4096 + off));
  uint4 gv = __ldg(reinterpret_cast<const uint4*>(gamma + off));
  const nv_bfloat162* b0 = reinterpret_cast<const nv_bfloat162*>(&v0);
  const nv_bfloat162* b1 = reinterpret_cast<const nv_bfloat162*>(&v1);
  const nv_bfloat162* b2 = reinterpret_cast<const nv_bfloat162*>(&v2);
  const nv_bfloat162* b3 = reinterpret_cast<const nv_bfloat162*>(&v3);

  nv_bfloat162 stash[4];
  float sumsq = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float2 f0 = __bfloat1622float2(b0[e]);
    float2 f1 = __bfloat1622float2(b1[e]);
    float2 f2 = __bfloat1622float2(b2[e]);
    float2 f3 = __bfloat1622float2(b3[e]);
    float2 ol;
    ol.x = p0 * f0.x + p1 * f1.x + p2 * f2.x + p3 * f3.x;
    ol.y = p0 * f0.y + p1 * f1.y + p2 * f2.y + p3 * f3.y;
    sumsq += ol.x * ol.x + ol.y * ol.y;
    stash[e] = __float22bfloat162_rn(ol);
  }
  sumsq = warp_reduce_sum_xor(sumsq);
  if (lane == 0) sq_warp[wid] = sumsq;
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 16; ++w)
    total_sq += sq_warp[w];
  float rsqrt_n = rsqrtf(total_sq * (1.0f / 4096.0f) + 1e-6f);

  const nv_bfloat162* gb = reinterpret_cast<const nv_bfloat162*>(&gv);
  uint4 outv;
  nv_bfloat162* ob = reinterpret_cast<nv_bfloat162*>(&outv);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    float2 sf = __bfloat1622float2(stash[e]);
    float2 gf = __bfloat1622float2(gb[e]);
    ob[e] = __float22bfloat162_rn(make_float2(sf.x * rsqrt_n * gf.x, sf.y * rsqrt_n * gf.y));
  }
  *reinterpret_cast<uint4*>(layer_out + tok * 4096 + off) = outv;
}

extern "C" int mhc_launch(
    const void* x,
    const void* res,
    const void* post,
    const void* comb,
    const void* fn,
    const void* scale,
    const void* base,
    const void* gamma,
    void* res_out,
    void* post_out,
    void* comb_out,
    void* layer_out,
    void* ws_u25,
    cudaStream_t stream,
    int rows) {
  if (rows < 1 || rows > 16 || (rows & (rows - 1))) return int(cudaErrorInvalidValue);
  dim3 g1(rows, 32);
  dim3 g2(rows, 2);
  mhc_post_split_k<<<g1, 256, 0, stream>>>(
      (const float*)comb,
      (const nv_bfloat16*)res,
      (const float*)post,
      (const nv_bfloat16*)x,
      (const float*)fn,
      (float*)ws_u25,
      (nv_bfloat16*)res_out);
  mhc_pre_norm<<<g2, 512, 0, stream>>>(
      (const float*)ws_u25,
      (const float*)scale,
      (const float*)base,
      (const nv_bfloat16*)res_out,
      (float*)post_out,
      (float*)comb_out,
      (nv_bfloat16*)layer_out,
      (const nv_bfloat16*)gamma);
  return int(cudaGetLastError());
}
