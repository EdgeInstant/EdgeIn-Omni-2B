
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Exact int8 -> fp32 via half2 (0x6400 = 1024.0; (b^0x80) in 0..255 => 1024+(b+128)-1152 = b, 100% exact!)
// Half the byte_perm & subtraction instructions compared to scalar fp32 unpack!
__device__ __forceinline__ void unpack16f(const int4& v, float* f) {
  const unsigned w[4] = {(unsigned)v.x, (unsigned)v.y, (unsigned)v.z, (unsigned)v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const unsigned u = w[i] ^ 0x80808080u;
    f[4 * i + 0] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650)) - 8388736.f;
    f[4 * i + 1] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651)) - 8388736.f;
    f[4 * i + 2] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652)) - 8388736.f;
    f[4 * i + 3] = __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653)) - 8388736.f;
  }
}

// Exact 4-bit unsigned nibble [0..15] -> signed [-8..7] in fp32 via half2 (0x64006400 | nibs) - 1032.0
__device__ __forceinline__ void unpack8_i4_h2(uint32_t u, float* f) {
  const __half2 bias = __float2half2_rn(-1032.0f);
  const uint32_t h04 = (u & 0x000F000Fu) | 0x64006400u;
  const uint32_t h15 = ((u >> 4) & 0x000F000Fu) | 0x64006400u;
  const uint32_t h26 = ((u >> 8) & 0x000F000Fu) | 0x64006400u;
  const uint32_t h37 = ((u >> 12) & 0x000F000Fu) | 0x64006400u;
  float2 p04 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h04), bias));
  float2 p15 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h15), bias));
  float2 p26 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h26), bias));
  float2 p37 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h37), bias));
  f[0] = p04.x; f[4] = p04.y;
  f[1] = p15.x; f[5] = p15.y;
  f[2] = p26.x; f[6] = p26.y;
  f[3] = p37.x; f[7] = p37.y;
}

__device__ __forceinline__ void unpack16_i4(const uint2& v, float* f) {
  unpack8_i4_h2(v.x, f);
  unpack8_i4_h2(v.y, f + 8);
}

__device__ __forceinline__ void unpack32_i4(const int4& v, float* f) {
  unpack8_i4_h2((uint32_t)v.x, f);
  unpack8_i4_h2((uint32_t)v.y, f + 8);
  unpack8_i4_h2((uint32_t)v.z, f + 16);
  unpack8_i4_h2((uint32_t)v.w, f + 24);
}

// round to nearest even bf16, kept in fp32 (finite values), with integer ops only
__device__ __forceinline__ float rbf_i(float v) {
  unsigned b = __float_as_uint(v);
  b += 0x7fffu + ((b >> 16) & 1u);
  return __uint_as_float(b & 0xffff0000u);
}

template <int MODE> __device__ __forceinline__ float deq(float q, float s) {
  return MODE == 0 ? rbf_i(q * s) : (MODE == 1 ? q * s : q);
}

__device__ __forceinline__ void load16(const bf16* p, float* f) {
  const int4 a = __ldg(reinterpret_cast<const int4*>(p));
  const int4 b = __ldg(reinterpret_cast<const int4*>(p) + 1);
  const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; i++) { float2 t = __bfloat1622float2(ha[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
#pragma unroll
  for (int i = 0; i < 4; i++) { float2 t = __bfloat1622float2(hb[i]); f[8 + 2 * i] = t.x; f[8 + 2 * i + 1] = t.y; }
}
__device__ __forceinline__ void load16(const float* p, float* f) {
  const float4* q = reinterpret_cast<const float4*>(p);
#pragma unroll
  for (int i = 0; i < 4; i++) { float4 t = __ldg(q + i); f[4 * i] = t.x; f[4 * i + 1] = t.y; f[4 * i + 2] = t.z; f[4 * i + 3] = t.w; }
}
template <typename T> __device__ __forceinline__ T fromf(float v);
template <> __device__ __forceinline__ bf16 fromf<bf16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ float fromf<float>(float v) { return v; }
template <typename T> __device__ __forceinline__ float tof(T v);
template <> __device__ __forceinline__ float tof<bf16>(bf16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float tof<float>(float v) { return v; }

// ------------------------------------------------------------------ GEMV W8A16 v6: hoisted R-way loads + half2 unpack + R=1,2,4,8
template <int M, int R, typename T, int MODE, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_kernel(const T* __restrict__ x, const int8_t* __restrict__ q,
    const float* __restrict__ scale, const T* __restrict__ bias, T* __restrict__ y, int N, int K, int split) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int groups = NW / split;
  const int grp = blockIdx.x * groups + warp / split;
  const int part = warp % split;
  const int row0 = grp * R;
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0.f;
  const int nchunk = K >> 4;
  const int per = (nchunk + split - 1) / split;
  const int c0 = part * per, c1 = min(nchunk, c0 + per);
  float s[R]; bool ok[R];
#pragma unroll
  for (int r = 0; r < R; r++) { ok[r] = row0 + r < N; s[r] = ok[r] ? scale[row0 + r] : 0.f; }
#pragma unroll 2
  for (int c = c0 + lane; c < c1; c += 32) {
    float xf[M][16];
#pragma unroll
    for (int m = 0; m < M; m++) load16(x + (size_t)m * K + (size_t)c * 16, xf[m]);
#pragma unroll
    for (int r = 0; r < R; r++) {
      int4 v = make_int4(0, 0, 0, 0);
      if (ok[r]) v = __ldg(reinterpret_cast<const int4*>(q + (size_t)(row0 + r) * K) + c);
      float qf[16]; unpack16f(v, qf);
      if (MODE != 2) {
#pragma unroll
        for (int i = 0; i < 16; i++) qf[i] = deq<MODE>(qf[i], s[r]);
      }
#pragma unroll
      for (int m = 0; m < M; m++) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
          a0 = fmaf(qf[i + 0], xf[m][i + 0], a0);
          a1 = fmaf(qf[i + 1], xf[m][i + 1], a1);
          a2 = fmaf(qf[i + 2], xf[m][i + 2], a2);
          a3 = fmaf(qf[i + 3], xf[m][i + 3], a3);
        }
        acc[r][m] += (a0 + a1) + (a2 + a3);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = warp_sum(acc[r][m]);
  if (split > 1) {
    __shared__ float red[NW][R][M];
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < M; m++) red[warp][r][m] = acc[r][m];
    }
    __syncthreads();
    if (part == 0 && lane == 0) {
      for (int p = 1; p < split; p++)
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
          for (int m = 0; m < M; m++) acc[r][m] += red[warp + p][r][m];
    }
  }
  if (part == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (!ok[r]) continue;
      const float b = bias ? tof<T>(bias[row0 + r]) : 0.f;
#pragma unroll
      for (int m = 0; m < M; m++) y[(size_t)m * N + row0 + r] = fromf<T>((MODE == 2 ? acc[r][m] * s[r] : acc[r][m]) + b);
    }
  }
}

template <int M, int R, typename T, int MODE>
static void launch_gemv(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s, const T* bias, torch::Tensor& y,
                        int N, int K, int split, cudaStream_t st) {
  const int groups = (N + R - 1) / R;
  if (split == 8) {
    gemv_kernel<M, R, T, MODE, 8><<<groups, 256, 0, st>>>((const T*)x.data_ptr(), q.data_ptr<int8_t>(), s.data_ptr<float>(), bias,
                                                          (T*)y.data_ptr(), N, K, 8);
  } else {
    const int per_block = 4 / split;
    const int blocks = (groups + per_block - 1) / per_block;
    gemv_kernel<M, R, T, MODE, 4><<<blocks, 128, 0, st>>>((const T*)x.data_ptr(), q.data_ptr<int8_t>(), s.data_ptr<float>(), bias,
                                                          (T*)y.data_ptr(), N, K, split);
  }
}

template <typename T, int MODE>
static void gemv_dispatch(const torch::Tensor& x, const torch::Tensor& q, const torch::Tensor& s, const T* bias, torch::Tensor& y,
                          int M, int N, int K, int R, int split, cudaStream_t st) {
#define GEMV_CASE(MM, RR) if (M == MM && R == RR) { launch_gemv<MM, RR, T, MODE>(x, q, s, bias, y, N, K, split, st); return; }
#define GEMV_R(MM) GEMV_CASE(MM, 1) GEMV_CASE(MM, 2) GEMV_CASE(MM, 4)
  GEMV_CASE(1, 8)
  GEMV_R(1) GEMV_R(2) GEMV_R(3) GEMV_R(4) GEMV_R(5) GEMV_R(6) GEMV_R(7) GEMV_R(8)
  TORCH_CHECK(false, "gemv: unsupported M/R ", M, " ", R);
}

torch::Tensor gemv_w8a16(torch::Tensor x, torch::Tensor q, torch::Tensor s, c10::optional<torch::Tensor> bias, int64_t R, int64_t split,
                         bool fast) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && s.is_cuda());
  TORCH_CHECK(q.dtype() == torch::kInt8 && s.dtype() == torch::kFloat32 && q.is_contiguous() && s.is_contiguous());
  const int K = q.size(1), N = q.size(0);
  TORCH_CHECK(K % 16 == 0, "gemv: K must be a multiple of 16");
  TORCH_CHECK(x.size(-1) == K && x.is_contiguous());
  TORCH_CHECK(split == 1 || split == 2 || split == 4 || split == 8);
  const int M = x.numel() / K;
  TORCH_CHECK(M >= 1 && M <= 8, "gemv: 1..8 rows");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)q.data_ptr() & 15) == 0, "gemv: 16-byte alignment");
  auto sizes = x.sizes().vec(); sizes.back() = N;
  auto y = torch::empty(sizes, x.options());
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  if (x.dtype() == torch::kBFloat16) {
    const bf16* b = bias.has_value() ? (const bf16*)bias->data_ptr() : nullptr;
    if (fast) gemv_dispatch<bf16, 2>(x, q, s, b, y, M, N, K, R, split, st);
    else gemv_dispatch<bf16, 0>(x, q, s, b, y, M, N, K, R, split, st);
  } else {
    TORCH_CHECK(x.dtype() == torch::kFloat32);
    const float* b = bias.has_value() ? bias->data_ptr<float>() : nullptr;
    gemv_dispatch<float, 1>(x, q, s, b, y, M, N, K, R, split, st);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// ------------------------------------------------------------------ W4A16 Group-128 Packed INT4 Kernels (v6: uint2 16-weight + half2 unpack + hoisted loads!)
// Fixes v5 warp under-utilization for K=2048: nchunk = K/16 = 128 => split=1,2,4 keep 100% of warp lanes active!
template <int M, int R, int NW>
__global__ void __launch_bounds__(NW * 32) gemv_w4a16_kernel(
    const bf16* __restrict__ x, const uint8_t* __restrict__ q4, const bf16* __restrict__ s4,
    const bf16* __restrict__ bias, bf16* __restrict__ y, int N, int K, int split) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int groups = NW / split;
  const int grp = blockIdx.x * groups + warp / split;
  const int part = warp % split;
  const int row0 = grp * R;
  const int nchunk = K >> 4;            // 16 weights per chunk (8 bytes uint2 of q4!)
  const int ngroups = K >> 7;           // K / 128 scale groups per row
  const int per = (nchunk + split - 1) / split;
  const int c0 = part * per, c1 = min(nchunk, c0 + per);
  bool ok[R];
  const uint2* qp[R];
  const bf16* sp[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    ok[r] = (row0 + r) < N;
    const int rr = ok[r] ? (row0 + r) : 0;
    qp[r] = reinterpret_cast<const uint2*>(q4 + (size_t)rr * (K >> 1));
    sp[r] = s4 + (size_t)rr * ngroups;
  }
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0.f;

#pragma unroll 2
  for (int c = c0 + lane; c < c1; c += 32) {
    const int g = c >> 3;
    float xf[M][16];
#pragma unroll
    for (int m = 0; m < M; m++) load16(x + (size_t)m * K + (size_t)c * 16, xf[m]);
    uint2 vr[R];
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      vr[r] = ok[r] ? __ldg(qp[r] + c) : make_uint2(0, 0);
      sc[r] = ok[r] ? __bfloat162float(__ldg(sp[r] + g)) : 0.f;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      float qf[16]; unpack16_i4(vr[r], qf);
#pragma unroll
      for (int m = 0; m < M; m++) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i += 4) {
          a0 = fmaf(qf[i + 0], xf[m][i + 0], a0);
          a1 = fmaf(qf[i + 1], xf[m][i + 1], a1);
          a2 = fmaf(qf[i + 2], xf[m][i + 2], a2);
          a3 = fmaf(qf[i + 3], xf[m][i + 3], a3);
        }
        acc[r][m] = fmaf((a0 + a1) + (a2 + a3), sc[r], acc[r][m]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = warp_sum(acc[r][m]);
  if (split > 1) {
    __shared__ float red[NW][R][M];
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < M; m++) red[warp][r][m] = acc[r][m];
    }
    __syncthreads();
    if (part == 0 && lane == 0) {
      for (int p = 1; p < split; p++)
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
          for (int m = 0; m < M; m++) acc[r][m] += red[warp + p][r][m];
    }
  }
  if (part == 0 && lane == 0) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      if (!ok[r]) continue;
      const float b = bias ? __bfloat162float(bias[row0 + r]) : 0.f;
#pragma unroll
      for (int m = 0; m < M; m++) y[(size_t)m * N + row0 + r] = __float2bfloat16_rn(acc[r][m] + b);
    }
  }
}

template <int M, int R>
static void launch_gemv_w4(const torch::Tensor& x, const torch::Tensor& q4, const torch::Tensor& s4, const bf16* bias,
                           torch::Tensor& y, int N, int K, int split, cudaStream_t st) {
  const int groups = (N + R - 1) / R;
  if (split == 8) {
    gemv_w4a16_kernel<M, R, 8><<<groups, 256, 0, st>>>((const bf16*)x.data_ptr(), q4.data_ptr<uint8_t>(), (const bf16*)s4.data_ptr(),
                                                       bias, (bf16*)y.data_ptr(), N, K, 8);
  } else {
    const int per_block = 4 / split;
    const int blocks = (groups + per_block - 1) / per_block;
    gemv_w4a16_kernel<M, R, 4><<<blocks, 128, 0, st>>>((const bf16*)x.data_ptr(), q4.data_ptr<uint8_t>(), (const bf16*)s4.data_ptr(),
                                                       bias, (bf16*)y.data_ptr(), N, K, split);
  }
}

torch::Tensor gemv_w4a16(torch::Tensor x, torch::Tensor q4, torch::Tensor s4, c10::optional<torch::Tensor> bias,
                         int64_t R, int64_t split) {
  TORCH_CHECK(x.is_cuda() && q4.is_cuda() && s4.is_cuda());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && q4.dtype() == torch::kUInt8 && s4.dtype() == torch::kBFloat16);
  const int N = q4.size(0), K = q4.size(1) * 2;
  TORCH_CHECK(K % 128 == 0 && s4.size(0) == N && s4.size(1) == K / 128);
  TORCH_CHECK(x.size(-1) == K && x.is_contiguous() && q4.is_contiguous() && s4.is_contiguous());
  TORCH_CHECK(split == 1 || split == 2 || split == 4 || split == 8);
  const int M = x.numel() / K;
  TORCH_CHECK(M >= 1 && M <= 8, "gemv_w4: 1..8 rows");
  auto sizes = x.sizes().vec(); sizes.back() = N;
  auto y = torch::empty(sizes, x.options());
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const bf16* bp = bias.has_value() ? (const bf16*)bias->data_ptr() : nullptr;
#define W4_CASE(MM, RR) if (M == MM && R == RR) { launch_gemv_w4<MM, RR>(x, q4, s4, bp, y, N, K, split, st); C10_CUDA_KERNEL_LAUNCH_CHECK(); return y; }
#define W4_R(MM) W4_CASE(MM, 1) W4_CASE(MM, 2) W4_CASE(MM, 4)
  W4_CASE(1, 8)
  W4_R(1) W4_R(2) W4_R(3) W4_R(4) W4_R(5) W4_R(6) W4_R(7) W4_R(8)
  TORCH_CHECK(false, "gemv_w4: unsupported M/R ", M, " ", R);
}

__global__ void expand_w4_kernel(const uint8_t* __restrict__ q4, const bf16* __restrict__ s4, bf16* __restrict__ out,
                                 int64_t N, int64_t K) {
  const int64_t nchunk = (N * K) >> 5;
  const int64_t cpr = K >> 5;
  const int64_t ng = K >> 7;
  for (int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; c < nchunk; c += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = c / cpr;
    const int64_t colc = c - row * cpr;
    const float sc = __bfloat162float(__ldg(s4 + row * ng + (colc >> 2)));
    float qf[32]; unpack32_i4(__ldg(reinterpret_cast<const int4*>(q4) + c), qf);
    __align__(16) __nv_bfloat162 h[16];
#pragma unroll
    for (int i = 0; i < 16; i++) h[i] = __floats2bfloat162_rn(qf[2 * i] * sc, qf[2 * i + 1] * sc);
    int4* o = reinterpret_cast<int4*>(out) + c * 4;
#pragma unroll
    for (int i = 0; i < 4; i++) o[i] = reinterpret_cast<int4*>(h)[i];
  }
}

void expand_w4(torch::Tensor q4, torch::Tensor s4, torch::Tensor out) {
  TORCH_CHECK(q4.is_contiguous() && s4.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(q4.dtype() == torch::kUInt8 && s4.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16);
  const int64_t N = q4.size(0), K = q4.size(1) * 2;
  TORCH_CHECK(K % 128 == 0 && out.numel() >= N * K);
  const at::cuda::OptionalCUDAGuard guard(q4.device());
  const int64_t nchunk = (N * K) >> 5;
  int blocks = (int)std::min<int64_t>((nchunk + 255) / 256, 65535);
  expand_w4_kernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      q4.data_ptr<uint8_t>(), (const bf16*)s4.data_ptr(), (bf16*)out.data_ptr(), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ expand: int8 -> bf16 / fp32, 16 elements per thread
template <typename T>
__global__ void expand_kernel(const int8_t* __restrict__ q, const float* __restrict__ s, T* __restrict__ out, int64_t N, int64_t K) {
  const int64_t nchunk = N * K / 16;
  for (int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; c < nchunk; c += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = (c * 16) / K;
    const float sc = s[row];
    float qi[16]; unpack16f(__ldg(reinterpret_cast<const int4*>(q) + c), qi);
    if (sizeof(T) == 2) {
      __align__(16) __nv_bfloat162 h[8];
#pragma unroll
      for (int i = 0; i < 8; i++) h[i] = __floats2bfloat162_rn(qi[2 * i] * sc, qi[2 * i + 1] * sc);
      int4* o = reinterpret_cast<int4*>(out) + c * 2;
      o[0] = reinterpret_cast<int4*>(h)[0];
      o[1] = reinterpret_cast<int4*>(h)[1];
    } else {
      float4* o = reinterpret_cast<float4*>(out) + c * 4;
#pragma unroll
      for (int i = 0; i < 4; i++)
        o[i] = make_float4(qi[4 * i] * sc, qi[4 * i + 1] * sc, qi[4 * i + 2] * sc, qi[4 * i + 3] * sc);
    }
  }
}

void expand_w8(torch::Tensor q, torch::Tensor s, torch::Tensor out) {
  TORCH_CHECK(q.is_contiguous() && out.is_contiguous() && q.dtype() == torch::kInt8 && s.dtype() == torch::kFloat32);
  const int64_t N = q.size(0), K = q.numel() / q.size(0);
  TORCH_CHECK(K % 16 == 0 && out.numel() >= N * K);
  const at::cuda::OptionalCUDAGuard guard(q.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int64_t nchunk = N * K / 16;
  const int threads = 256;
  int blocks = (int)std::min<int64_t>((nchunk + threads - 1) / threads, 65535);
  if (out.dtype() == torch::kBFloat16)
    expand_kernel<bf16><<<blocks, threads, 0, st>>>(q.data_ptr<int8_t>(), s.data_ptr<float>(), (bf16*)out.data_ptr(), N, K);
  else {
    TORCH_CHECK(out.dtype() == torch::kFloat32);
    expand_kernel<float><<<blocks, threads, 0, st>>>(q.data_ptr<int8_t>(), s.data_ptr<float>(), out.data_ptr<float>(), N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ MEGA-KERNEL: Fused conv4 + GDN step + rmsnorm_gated (T=1 decode!)
// Replaces 3 separate kernel launches & 2 global HBM round-trips per linear-attention layer (18 layers => 36 launches saved!).
// Layout: p [1, cd + vd + 2*H] bf16 with cd = 3*H*128, vd = H*128, DK = DV = 128.
// 1 block per head (H=16 blocks), 512 threads/block = 4 row-stripes (rs=0..3) x 128 cols:
//   Phase A: rs=0 conv4(q), rs=1 conv4(k), rs=2 conv4(v), rs=3 load(z, norm_w, gt, bt) ALL in parallel!
//   Phase B: 4-way split-DK (32 rows/thread => S[32] in regs, ZERO spill!) read rec & dot S^T k
//   Phase C: delta = (v - kvm) * bt, update rec in-place, dot S^T q
//   Phase D: rs=0 sums 4 partials -> rmsnorm_gated -> write final y [1, H*128]!
__device__ __forceinline__ float conv4_step_1ch(const bf16 x_new, bf16* __restrict__ st_row, const bf16* __restrict__ w_row) {
  // 4 bf16 = 8 bytes => vectorized uint2 load & store
  uint2 sv = *reinterpret_cast<const uint2*>(st_row);
  uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_row));
  const __nv_bfloat162* sh = reinterpret_cast<const __nv_bfloat162*>(&sv);
  const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
  float2 s01 = __bfloat1622float2(sh[0]);
  float2 s23 = __bfloat1622float2(sh[1]);
  float2 w01 = __bfloat1622float2(wh[0]);
  float2 w23 = __bfloat1622float2(wh[1]);
  // Shift: [s1, s2, s3, x_new]
  const float xn = __bfloat162float(x_new);
  float acc = w01.x * s01.y + w01.y * s23.x + w23.x * s23.y + w23.y * xn;
  acc = acc / (1.f + expf(-acc));
  __nv_bfloat162 nsh[2];
  nsh[0] = __floats2bfloat162_rn(s01.y, s23.x);
  nsh[1] = __floats2bfloat162_rn(s23.y, xn);
  *reinterpret_cast<uint2*>(st_row) = *reinterpret_cast<const uint2*>(nsh);
  return rbf(acc);
}

__global__ void __launch_bounds__(512) conv4_gdn_rmsnorm_gated_step_kernel(
    const bf16* __restrict__ p, bf16* __restrict__ conv_state, const bf16* __restrict__ conv_w,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ rec, const bf16* __restrict__ norm_w, bf16* __restrict__ out,
    int H, float eps) {
  constexpr int D = 128;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int rs = tid >> 7;        // 0..3 (stripe of 32 DK rows)
  const int col = tid & 127;      // 0..127 (channel / DV col)
  const int w_in_rs = col >> 5;   // 0..3 (warp within the 128-thread stripe)
  const int lane = col & 31;

  const int kd = H * D;           // 2048
  const int cd = 3 * kd;          // 6144
  const int zo = cd;              // 6144
  const int bo = cd + kd;         // 8192

  __shared__ float sq[D], sk[D], sv[D], sz[D], snw[D];
  __shared__ float spart[4][D];
  __shared__ float sred_q[4], sred_k[4], sred_o[4];
  __shared__ float s_gt, s_bt;

  // Phase A: Parallel conv4 on q (rs=0), k (rs=1), v (rs=2), and prefetch z/norm_w/gt/bt (rs=3)
  if (rs == 0) {
    const int ch = h * D + col;
    float qv = conv4_step_1ch(p[ch], conv_state + ch * 4, conv_w + ch * 4);
    sq[col] = qv;
    float ws = warp_sum(qv * qv);
    if (lane == 0) sred_q[w_in_rs] = ws;
  } else if (rs == 1) {
    const int ch = kd + h * D + col;
    float kv = conv4_step_1ch(p[ch], conv_state + ch * 4, conv_w + ch * 4);
    sk[col] = kv;
    float ws = warp_sum(kv * kv);
    if (lane == 0) sred_k[w_in_rs] = ws;
  } else if (rs == 2) {
    const int ch = 2 * kd + h * D + col;
    sv[col] = conv4_step_1ch(p[ch], conv_state + ch * 4, conv_w + ch * 4);
  } else {
    sz[col] = __bfloat162float(p[zo + h * D + col]);
    snw[col] = __bfloat162float(norm_w[col]);
    if (col == 0) {
      const float av = __bfloat162float(p[bo + H + h]) + dt_bias[h];
      const float sp_ = av > 20.f ? av : log1pf(expf(av));
      s_gt = expf(-expf(A_log[h]) * sp_);
      s_bt = rbf(1.f / (1.f + expf(-__bfloat162float(p[bo + h]))));
    }
  }
  __syncthreads();

  // Normalize sq & sk in shared memory (only rs=0 and rs=1 needed)
  if (rs == 0) {
    const float ssq = (sred_q[0] + sred_q[1]) + (sred_q[2] + sred_q[3]);
    sq[col] = sq[col] * rsqrtf(ssq + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)
  } else if (rs == 1) {
    const float ssk = (sred_k[0] + sred_k[1]) + (sred_k[2] + sred_k[3]);
    sk[col] = sk[col] * rsqrtf(ssk + 1e-6f);
  }
  __syncthreads();

  // Phase B: 4-way split-DK load S[32] & dot S^T k (perfect 512B coalesced reads!)
  const int dk0 = rs * 32;
  float* sp_row = rec + (size_t)h * D * D + (size_t)dk0 * D + col;
  float S[32];
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    S[i + 0] = sp_row[(size_t)(i + 0) * D];
    S[i + 1] = sp_row[(size_t)(i + 1) * D];
    S[i + 2] = sp_row[(size_t)(i + 2) * D];
    S[i + 3] = sp_row[(size_t)(i + 3) * D];
    d0 = fmaf(S[i + 0], sk[dk0 + i + 0], d0);
    d1 = fmaf(S[i + 1], sk[dk0 + i + 1], d1);
    d2 = fmaf(S[i + 2], sk[dk0 + i + 2], d2);
    d3 = fmaf(S[i + 3], sk[dk0 + i + 3], d3);
  }
  spart[rs][col] = (d0 + d1) + (d2 + d3);
  __syncthreads();

  // Phase C: Delta update + write back S[32] + dot S^T q
  const float gt = s_gt;
  const float bt = s_bt;
  const float kvm = ((spart[0][col] + spart[1][col]) + (spart[2][col] + spart[3][col])) * gt;
  const float delta = (sv[col] - kvm) * bt;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    S[i + 0] = fmaf(S[i + 0], gt, sk[dk0 + i + 0] * delta); o0 = fmaf(S[i + 0], sq[dk0 + i + 0], o0);
    S[i + 1] = fmaf(S[i + 1], gt, sk[dk0 + i + 1] * delta); o1 = fmaf(S[i + 1], sq[dk0 + i + 1], o1);
    S[i + 2] = fmaf(S[i + 2], gt, sk[dk0 + i + 2] * delta); o2 = fmaf(S[i + 2], sq[dk0 + i + 2], o2);
    S[i + 3] = fmaf(S[i + 3], gt, sk[dk0 + i + 3] * delta); o3 = fmaf(S[i + 3], sq[dk0 + i + 3], o3);
    sp_row[(size_t)(i + 0) * D] = S[i + 0];
    sp_row[(size_t)(i + 1) * D] = S[i + 1];
    sp_row[(size_t)(i + 2) * D] = S[i + 2];
    sp_row[(size_t)(i + 3) * D] = S[i + 3];
  }
  spart[rs][col] = (o0 + o1) + (o2 + o3);
  __syncthreads();

  // Phase D: Fused rmsnorm_gated on rs=0
  if (rs == 0) {
    const float ov = rbf((spart[0][col] + spart[1][col]) + (spart[2][col] + spart[3][col]));
    float ws = warp_sum(ov * ov);
    if (lane == 0) sred_o[w_in_rs] = ws;
    __syncthreads();
    const float sso = (sred_o[0] + sred_o[1]) + (sred_o[2] + sred_o[3]);
    const float r = rsqrtf(sso / (float)D + eps);
    const float g = sz[col];
    const float res = ov * r * snw[col] * g * (1.f / (1.f + expf(-g)));
    out[h * D + col] = __float2bfloat16_rn(res);
  } else {
    __syncthreads(); // match barrier for all threads in block
  }
}

torch::Tensor conv4_gdn_rmsnorm_gated_step(
    torch::Tensor p, torch::Tensor conv_state, torch::Tensor conv_w,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor rec, torch::Tensor norm_w, int64_t H, double eps) {
  TORCH_CHECK(p.is_contiguous() && conv_state.is_contiguous() && conv_w.is_contiguous() && rec.is_contiguous());
  TORCH_CHECK(rec.size(0) == H && rec.size(1) == 128 && rec.size(2) == 128);
  auto out = torch::empty({1, H * 128}, p.options());
  const at::cuda::OptionalCUDAGuard guard(p.device());
  conv4_gdn_rmsnorm_gated_step_kernel<<<H, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const bf16*)p.data_ptr(), (bf16*)conv_state.data_ptr(), (const bf16*)conv_w.data_ptr(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
      rec.data_ptr<float>(), (const bf16*)norm_w.data_ptr(), (bf16*)out.data_ptr(), (int)H, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ------------------------------------------------------------------ gated delta rule (short prefill T > 1)
template <int DK>
__global__ void __launch_bounds__(32) gdn_kernel(const bf16* __restrict__ qkv, int ld, int koff, int voff,
    const bf16* __restrict__ a, const bf16* __restrict__ b, int ldab, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, bf16* __restrict__ o, int T, int H, int DV, float scale, int zero_state) {
  const int h = blockIdx.x, lane = threadIdx.x, col = blockIdx.y * 32 + lane;
  __shared__ float sq[DK], sk[DK];
  float S[DK];
  float* sp = state + (size_t)h * DK * DV + col;
#pragma unroll
  for (int i = 0; i < DK; i++) S[i] = zero_state ? 0.f : sp[(size_t)i * DV];
  const float Aexp = expf(A_log[h]);
  const float dtb = dt_bias[h];
  constexpr int E = DK / 32;
  for (int t = 0; t < T; t++) {
    const bf16* row = qkv + (size_t)t * ld;
    float qv[E], kv[E], ssq = 0.f, ssk = 0.f;
#pragma unroll
    for (int e = 0; e < E; e++) {
      qv[e] = __bfloat162float(row[h * DK + lane * E + e]);
      kv[e] = __bfloat162float(row[koff + h * DK + lane * E + e]);
      ssq += qv[e] * qv[e]; ssk += kv[e] * kv[e];
    }
    ssq = warp_sum(ssq); ssk = warp_sum(ssk);
    const float rq = 1.f / sqrtf(ssq + 1e-6f), rk = 1.f / sqrtf(ssk + 1e-6f);
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; e++) { sq[lane * E + e] = qv[e] * rq * scale; sk[lane * E + e] = kv[e] * rk; }
    __syncwarp();
    const float av = __bfloat162float(a[(size_t)t * ldab + h]) + dtb;
    const float sp_ = av > 20.f ? av : log1pf(expf(av));
    const float gt = expf(-Aexp * sp_);
    const float bt = rbf(1.f / (1.f + expf(-__bfloat162float(b[(size_t)t * ldab + h]))));
    const float vt = __bfloat162float(row[voff + h * DV + col]);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
    for (int i = 0; i < DK; i += 4) {
      d0 = fmaf(S[i], sk[i], d0); d1 = fmaf(S[i + 1], sk[i + 1], d1);
      d2 = fmaf(S[i + 2], sk[i + 2], d2); d3 = fmaf(S[i + 3], sk[i + 3], d3);
    }
    const float kvm = ((d0 + d1) + (d2 + d3)) * gt;
    const float delta = (vt - kvm) * bt;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
    for (int i = 0; i < DK; i += 4) {
      S[i] = fmaf(S[i], gt, sk[i] * delta);         o0 = fmaf(S[i], sq[i], o0);
      S[i + 1] = fmaf(S[i + 1], gt, sk[i + 1] * delta); o1 = fmaf(S[i + 1], sq[i + 1], o1);
      S[i + 2] = fmaf(S[i + 2], gt, sk[i + 2] * delta); o2 = fmaf(S[i + 2], sq[i + 2], o2);
      S[i + 3] = fmaf(S[i + 3], gt, sk[i + 3] * delta); o3 = fmaf(S[i + 3], sq[i + 3], o3);
    }
    o[((size_t)t * H + h) * DV + col] = __float2bfloat16_rn((o0 + o1) + (o2 + o3));
  }
#pragma unroll
  for (int i = 0; i < DK; i++) sp[(size_t)i * DV] = S[i];
}

void gdn(torch::Tensor qkv, int64_t koff, int64_t voff, torch::Tensor a, torch::Tensor b, torch::Tensor A_log, torch::Tensor dt_bias,
         torch::Tensor state, torch::Tensor o, int64_t H, bool zero_state) {
  const int T = qkv.size(0), ld = qkv.size(1);
  const int DK = state.size(1), DV = state.size(2);
  TORCH_CHECK(DK == 128 && DV % 32 == 0 && qkv.is_contiguous() && state.is_contiguous() && state.dtype() == torch::kFloat32);
  const at::cuda::OptionalCUDAGuard guard(qkv.device());
  dim3 grid(H, DV / 32);
  gdn_kernel<128><<<grid, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const bf16*)qkv.data_ptr(), ld, koff, voff,
      (const bf16*)a.data_ptr(), (const bf16*)b.data_ptr(), a.stride(0), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
      state.data_ptr<float>(), (bf16*)o.data_ptr(), T, H, DV, 1.f / sqrtf((float)DK), zero_state ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ depthwise causal conv, width 4, + SiLU (prefill)
__global__ void conv4_kernel(const bf16* __restrict__ x, int ldx, bf16* __restrict__ state, const bf16* __restrict__ w, bf16* __restrict__ out,
                             int T, int D, int zero_state) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= D) return;
  float w0 = __bfloat162float(w[d * 4]), w1 = __bfloat162float(w[d * 4 + 1]), w2 = __bfloat162float(w[d * 4 + 2]), w3 = __bfloat162float(w[d * 4 + 3]);
  bf16 s0, s1, s2, s3;
  if (zero_state) { s0 = s1 = s2 = s3 = __float2bfloat16_rn(0.f); }
  else { s0 = state[d * 4]; s1 = state[d * 4 + 1]; s2 = state[d * 4 + 2]; s3 = state[d * 4 + 3]; }
  for (int t = 0; t < T; t++) {
    const bf16 xt = x[(size_t)t * ldx + d];
    s0 = s1; s1 = s2; s2 = s3; s3 = xt;
    float acc = w0 * __bfloat162float(s0) + w1 * __bfloat162float(s1) + w2 * __bfloat162float(s2) + w3 * __bfloat162float(s3);
    acc = acc / (1.f + expf(-acc));
    out[(size_t)t * D + d] = __float2bfloat16_rn(acc);
  }
  state[d * 4] = s0; state[d * 4 + 1] = s1; state[d * 4 + 2] = s2; state[d * 4 + 3] = s3;
}

void conv4(torch::Tensor x, torch::Tensor state, torch::Tensor w, torch::Tensor out, bool zero_state) {
  const int T = x.size(0), D = state.size(0);
  TORCH_CHECK(x.stride(1) == 1 && state.is_contiguous() && w.is_contiguous() && out.is_contiguous());
  const at::cuda::OptionalCUDAGuard guard(x.device());
  conv4_kernel<<<(D + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const bf16*)x.data_ptr(), x.stride(0), (bf16*)state.data_ptr(),
      (const bf16*)w.data_ptr(), (bf16*)out.data_ptr(), T, D, zero_state ? 1 : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ Fused Q/K RMSNorm + Precomputed RoPE + Static KV Cache Write
template <int MODE, int GATED>
__global__ void __launch_bounds__(32) qk_norm_rope_kv_kernel(
    const bf16* __restrict__ p, const bf16* __restrict__ q_norm_w, const bf16* __restrict__ k_norm_w,
    const bf16* __restrict__ cos_tab, const bf16* __restrict__ sin_tab,
    const int64_t* __restrict__ posp, const int64_t* __restrict__ lenp,
    bf16* __restrict__ q_out, bf16* __restrict__ gate_out, bf16* __restrict__ kc, bf16* __restrict__ vc,
    int Hq, int Hk, int D, int rot_dim, int Lmax, float eps) {
  const int b = blockIdx.x, lane = threadIdx.x;
  const int rope_pos = (int)posp[0];
  const int kv_pos = (int)lenp[0] - 1;
  const int q_stride = GATED ? (2 * D) : D;
  const int k_off = Hq * q_stride;
  const int v_off = k_off + Hk * D;
  const int half_rot = rot_dim >> 1;

  if (b < Hq) {
    const bf16* qp = p + b * q_stride;
    if (GATED) {
      const bf16* gp = qp + D;
      bf16* go = gate_out + b * D;
      for (int i = lane; i < D; i += 32) go[i] = gp[i];
    }
    float ss = 0.f;
    float v[8];
    const int E = D >> 5;
#pragma unroll
    for (int e = 0; e < E; e++) {
      float x = __bfloat162float(qp[e * 32 + lane]);
      v[e] = x; ss += x * x;
    }
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / (float)D + eps);
    __shared__ float sq[256];
#pragma unroll
    for (int e = 0; e < E; e++) {
      const int idx = e * 32 + lane;
      const float wv = __bfloat162float(q_norm_w[idx]);
      float nv = v[e] * r;
      nv = MODE == 0 ? nv * (1.f + wv) : wv * rbf(nv);
      sq[idx] = rbf(nv);
    }
    __syncwarp();
    const bf16* cp = cos_tab + (size_t)rope_pos * rot_dim;
    const bf16* sp = sin_tab + (size_t)rope_pos * rot_dim;
    bf16* qo = q_out + b * D;
    for (int i = lane; i < D; i += 32) {
      float res;
      if (i < rot_dim) {
        const float c = __bfloat162float(cp[i]);
        const float s = __bfloat162float(sp[i]);
        const float xi = sq[i];
        const float xr = (i < half_rot) ? (-sq[i + half_rot]) : sq[i - half_rot];
        res = xi * c + xr * s;
      } else {
        res = sq[i];
      }
      qo[i] = __float2bfloat16_rn(res);
    }
  } else if (b < Hq + Hk) {
    const int hk = b - Hq;
    const bf16* kp = p + k_off + hk * D;
    float ss = 0.f;
    float v[8];
    const int E = D >> 5;
#pragma unroll
    for (int e = 0; e < E; e++) {
      float x = __bfloat162float(kp[e * 32 + lane]);
      v[e] = x; ss += x * x;
    }
    ss = warp_sum(ss);
    const float r = rsqrtf(ss / (float)D + eps);
    __shared__ float sk[256];
#pragma unroll
    for (int e = 0; e < E; e++) {
      const int idx = e * 32 + lane;
      const float wv = __bfloat162float(k_norm_w[idx]);
      float nv = v[e] * r;
      nv = MODE == 0 ? nv * (1.f + wv) : wv * rbf(nv);
      sk[idx] = rbf(nv);
    }
    __syncwarp();
    const bf16* cp = cos_tab + (size_t)rope_pos * rot_dim;
    const bf16* sp = sin_tab + (size_t)rope_pos * rot_dim;
    bf16* ko = kc + ((size_t)hk * Lmax + kv_pos) * D;
    for (int i = lane; i < D; i += 32) {
      float res;
      if (i < rot_dim) {
        const float c = __bfloat162float(cp[i]);
        const float s = __bfloat162float(sp[i]);
        const float xi = sk[i];
        const float xr = (i < half_rot) ? (-sk[i + half_rot]) : sk[i - half_rot];
        res = xi * c + xr * s;
      } else {
        res = sk[i];
      }
      ko[i] = __float2bfloat16_rn(res);
    }
  } else {
    const int hk = b - Hq - Hk;
    const bf16* vp = p + v_off + hk * D;
    bf16* vo = vc + ((size_t)hk * Lmax + kv_pos) * D;
    for (int i = lane; i < D; i += 32) vo[i] = vp[i];
  }
}

void qk_norm_rope_kv(torch::Tensor p, torch::Tensor q_norm_w, torch::Tensor k_norm_w,
                     torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos, torch::Tensor len,
                     torch::Tensor q_out, c10::optional<torch::Tensor> gate_out,
                     torch::Tensor kc, torch::Tensor vc,
                     int64_t Hq, int64_t Hk, int64_t D, double eps, int64_t mode, bool gated) {
  const int Lmax = kc.size(1), rot_dim = cos_tab.size(1);
  TORCH_CHECK(D <= 256 && D % 32 == 0 && p.is_contiguous() && cos_tab.is_contiguous() && sin_tab.is_contiguous());
  const at::cuda::OptionalCUDAGuard guard(p.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int blocks = Hq + 2 * Hk;
  bf16* gp = gate_out.has_value() ? (bf16*)gate_out->data_ptr() : nullptr;
  if (mode == 0 && gated) {
    qk_norm_rope_kv_kernel<0, 1><<<blocks, 32, 0, st>>>((const bf16*)p.data_ptr(), (const bf16*)q_norm_w.data_ptr(),
        (const bf16*)k_norm_w.data_ptr(), (const bf16*)cos_tab.data_ptr(), (const bf16*)sin_tab.data_ptr(),
        pos.data_ptr<int64_t>(), len.data_ptr<int64_t>(), (bf16*)q_out.data_ptr(), gp, (bf16*)kc.data_ptr(), (bf16*)vc.data_ptr(),
        Hq, Hk, D, rot_dim, Lmax, (float)eps);
  } else if (mode == 1 && !gated) {
    qk_norm_rope_kv_kernel<1, 0><<<blocks, 32, 0, st>>>((const bf16*)p.data_ptr(), (const bf16*)q_norm_w.data_ptr(),
        (const bf16*)k_norm_w.data_ptr(), (const bf16*)cos_tab.data_ptr(), (const bf16*)sin_tab.data_ptr(),
        pos.data_ptr<int64_t>(), len.data_ptr<int64_t>(), (bf16*)q_out.data_ptr(), gp, (bf16*)kc.data_ptr(), (bf16*)vc.data_ptr(),
        Hq, Hk, D, rot_dim, Lmax, (float)eps);
  } else if (mode == 0 && !gated) {
    qk_norm_rope_kv_kernel<0, 0><<<blocks, 32, 0, st>>>((const bf16*)p.data_ptr(), (const bf16*)q_norm_w.data_ptr(),
        (const bf16*)k_norm_w.data_ptr(), (const bf16*)cos_tab.data_ptr(), (const bf16*)sin_tab.data_ptr(),
        pos.data_ptr<int64_t>(), len.data_ptr<int64_t>(), (bf16*)q_out.data_ptr(), gp, (bf16*)kc.data_ptr(), (bf16*)vc.data_ptr(),
        Hq, Hk, D, rot_dim, Lmax, (float)eps);
  } else {
    qk_norm_rope_kv_kernel<1, 1><<<blocks, 32, 0, st>>>((const bf16*)p.data_ptr(), (const bf16*)q_norm_w.data_ptr(),
        (const bf16*)k_norm_w.data_ptr(), (const bf16*)cos_tab.data_ptr(), (const bf16*)sin_tab.data_ptr(),
        pos.data_ptr<int64_t>(), len.data_ptr<int64_t>(), (bf16*)q_out.data_ptr(), gp, (bf16*)kc.data_ptr(), (bf16*)vc.data_ptr(),
        Hq, Hk, D, rot_dim, Lmax, (float)eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ------------------------------------------------------------------ Single-Launch Cooperative Multi-Warp Attention (dattn_single_gated)
// Eliminates split-K global buffers & dattn_combine_gated completely! Ideal for Talker (Hkv=8, D=128) and interactive LM!
template <int D, int G, int NW>
__global__ void __launch_bounds__(NW * 32) dattn_single_gated_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
    const int64_t* __restrict__ lenp, const bf16* __restrict__ gate, bf16* __restrict__ out,
    int Lmax, float scale) {
  constexpr int E = D / 32;
  const int hk = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int L = (int)lenp[0];
  float qv[G][E], m[G], l[G], acc[G][E];
#pragma unroll
  for (int g = 0; g < G; g++) {
    m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < E; e++) { qv[g][e] = __bfloat162float(q[(hk * G + g) * D + lane * E + e]); acc[g][e] = 0.f; }
  }
  for (int p = warp; p < L; p += NW) {
    const bf16* kr = kc + ((size_t)hk * Lmax + p) * D + lane * E;
    const bf16* vr = vc + ((size_t)hk * Lmax + p) * D + lane * E;
    float kf[E], vf[E];
    if constexpr (E == 8) {
      const int4 kv = __ldg(reinterpret_cast<const int4*>(kr));
      const int4 vv = __ldg(reinterpret_cast<const int4*>(vr));
      const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 kt = __bfloat1622float2(kh[i]); kf[2*i] = kt.x; kf[2*i+1] = kt.y;
        float2 vt = __bfloat1622float2(vh[i]); vf[2*i] = vt.x; vf[2*i+1] = vt.y;
      }
    } else if constexpr (E == 4) {
      const int2 kv = __ldg(reinterpret_cast<const int2*>(kr));
      const int2 vv = __ldg(reinterpret_cast<const int2*>(vr));
      const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float2 kt = __bfloat1622float2(kh[i]); kf[2*i] = kt.x; kf[2*i+1] = kt.y;
        float2 vt = __bfloat1622float2(vh[i]); vf[2*i] = vt.x; vf[2*i+1] = vt.y;
      }
    } else {
#pragma unroll
      for (int e = 0; e < E; e++) { kf[e] = __bfloat162float(kr[e]); vf[e] = __bfloat162float(vr[e]); }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      float sdot = 0.f;
#pragma unroll
      for (int e = 0; e < E; e++) sdot = fmaf(qv[g][e], kf[e], sdot);
      sdot = warp_sum(sdot) * scale;
      const float mn = fmaxf(m[g], sdot);
      const float c = expf(m[g] - mn), pe = expf(sdot - mn);
      l[g] = l[g] * c + pe;
#pragma unroll
      for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * c + pe * vf[e];
      m[g] = mn;
    }
  }
  __shared__ float sm[NW][G][2];
  __shared__ float sa[NW][G][D];
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < G; g++) { sm[warp][g][0] = m[g]; sm[warp][g][1] = l[g]; }
  }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < E; e++) sa[warp][g][lane * E + e] = acc[g][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < G * D; idx += NW * 32) {
    const int g = idx / D, d = idx % D;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, sm[w][g][0]);
    float lt = 0.f, at = 0.f;
    if (M > -INFINITY) {
#pragma unroll
      for (int w = 0; w < NW; w++) {
        if (sm[w][g][0] == -INFINITY) continue;
        const float f = expf(sm[w][g][0] - M);
        lt += sm[w][g][1] * f; at += sa[w][g][d] * f;
      }
    }
    float v = lt > 0.f ? at / lt : 0.f;
    const int hq = hk * G + g;
    if (gate) {
      const float gv = __bfloat162float(gate[(size_t)hq * D + d]);
      v = rbf(v) * rbf(1.f / (1.f + expf(-gv)));
    }
    out[(size_t)hq * D + d] = __float2bfloat16_rn(v);
  }
}

torch::Tensor dattn_single_gated(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor len,
                                 c10::optional<torch::Tensor> gate, double scale) {
  const int Hq = q.size(0), D = q.size(1), Hkv = kc.size(0), Lmax = kc.size(1);
  const int G = Hq / Hkv;
  auto out = torch::empty({Hq, D}, q.options());
  const at::cuda::OptionalCUDAGuard guard(q.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const bf16* gp = gate.has_value() ? (const bf16*)gate->data_ptr() : nullptr;
#define DSING(DD, GG, NWW) if (D == DD && G == GG) { dattn_single_gated_kernel<DD, GG, NWW><<<Hkv, NWW * 32, 0, st>>>( \
      (const bf16*)q.data_ptr(), (const bf16*)kc.data_ptr(), (const bf16*)vc.data_ptr(), \
      len.data_ptr<int64_t>(), gp, (bf16*)out.data_ptr(), Lmax, (float)scale); } else
  DSING(256, 4, 8) DSING(128, 2, 8) DSING(128, 4, 8) DSING(128, 1, 8) DSING(64, 2, 4) DSING(64, 1, 4)
  { TORCH_CHECK(false, "dattn_single_gated: unsupported D/G ", D, " ", G); }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ------------------------------------------------------------------ Split-K decode attention (for long context L > 1024)
template <int D, int G>
__global__ void __launch_bounds__(128) dattn_kernel(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
    const int64_t* __restrict__ lenp, float* __restrict__ part, float* __restrict__ ml, int Lmax, int chunk, float scale) {
  constexpr int E = D / 32;
  const int hk = blockIdx.x, sp = blockIdx.y, S = gridDim.y;
  const int L = (int)lenp[0];
  const int p0 = sp * chunk;
  if (p0 >= L) {
    if (threadIdx.x < G) {
      const int hq = hk * G + threadIdx.x;
      ml[((size_t)hq * S + sp) * 2] = -INFINITY;
      ml[((size_t)hq * S + sp) * 2 + 1] = 0.f;
    }
    return;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int p1 = min(L, p0 + chunk);
  float qv[G][E], m[G], l[G], acc[G][E];
#pragma unroll
  for (int g = 0; g < G; g++) {
    m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < E; e++) { qv[g][e] = __bfloat162float(q[(hk * G + g) * D + lane * E + e]); acc[g][e] = 0.f; }
  }
  for (int p = p0 + warp; p < p1; p += 4) {
    const bf16* kr = kc + ((size_t)hk * Lmax + p) * D + lane * E;
    const bf16* vr = vc + ((size_t)hk * Lmax + p) * D + lane * E;
    float kf[E], vf[E];
    if constexpr (E == 8) {
      const int4 kv = __ldg(reinterpret_cast<const int4*>(kr));
      const int4 vv = __ldg(reinterpret_cast<const int4*>(vr));
      const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 kt = __bfloat1622float2(kh[i]); kf[2*i] = kt.x; kf[2*i+1] = kt.y;
        float2 vt = __bfloat1622float2(vh[i]); vf[2*i] = vt.x; vf[2*i+1] = vt.y;
      }
    } else if constexpr (E == 4) {
      const int2 kv = __ldg(reinterpret_cast<const int2*>(kr));
      const int2 vv = __ldg(reinterpret_cast<const int2*>(vr));
      const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&kv);
      const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float2 kt = __bfloat1622float2(kh[i]); kf[2*i] = kt.x; kf[2*i+1] = kt.y;
        float2 vt = __bfloat1622float2(vh[i]); vf[2*i] = vt.x; vf[2*i+1] = vt.y;
      }
    } else {
#pragma unroll
      for (int e = 0; e < E; e++) { kf[e] = __bfloat162float(kr[e]); vf[e] = __bfloat162float(vr[e]); }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      float sdot = 0.f;
#pragma unroll
      for (int e = 0; e < E; e++) sdot = fmaf(qv[g][e], kf[e], sdot);
      sdot = warp_sum(sdot) * scale;
      const float mn = fmaxf(m[g], sdot);
      const float c = expf(m[g] - mn), pe = expf(sdot - mn);
      l[g] = l[g] * c + pe;
#pragma unroll
      for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * c + pe * vf[e];
      m[g] = mn;
    }
  }
  __shared__ float sm[4][G][2];
  __shared__ float sa[4][G][D];
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < G; g++) { sm[warp][g][0] = m[g]; sm[warp][g][1] = l[g]; }
  }
#pragma unroll
  for (int g = 0; g < G; g++)
#pragma unroll
    for (int e = 0; e < E; e++) sa[warp][g][lane * E + e] = acc[g][e];
  __syncthreads();
  for (int idx = threadIdx.x; idx < G * D; idx += 128) {
    const int g = idx / D, d = idx % D;
    float M = -INFINITY;
    for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w][g][0]);
    float lt = 0.f, at = 0.f;
    if (M > -INFINITY) {
      for (int w = 0; w < 4; w++) {
        if (sm[w][g][0] == -INFINITY) continue;
        const float f = expf(sm[w][g][0] - M);
        lt += sm[w][g][1] * f; at += sa[w][g][d] * f;
      }
    }
    const int hq = hk * G + g;
    part[((size_t)hq * S + sp) * D + d] = at;
    if (d == 0) { ml[((size_t)hq * S + sp) * 2] = M; ml[((size_t)hq * S + sp) * 2 + 1] = lt; }
  }
}

__global__ void dattn_combine_gated(const float* __restrict__ part, const float* __restrict__ ml,
                                    const bf16* __restrict__ gate, bf16* __restrict__ out, int S, int D) {
  const int hq = blockIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < S; s++) M = fmaxf(M, ml[((size_t)hq * S + s) * 2]);
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float lt = 0.f, at = 0.f;
    for (int s = 0; s < S; s++) {
      const float ms = ml[((size_t)hq * S + s) * 2];
      if (ms == -INFINITY) continue;
      const float f = expf(ms - M);
      lt += ml[((size_t)hq * S + s) * 2 + 1] * f; at += part[((size_t)hq * S + s) * D + d] * f;
    }
    float v = lt > 0.f ? at / lt : 0.f;
    if (gate) {
      const float g = __bfloat162float(gate[(size_t)hq * D + d]);
      v = rbf(v) * rbf(1.f / (1.f + expf(-g)));
    }
    out[(size_t)hq * D + d] = __float2bfloat16_rn(v);
  }
}

torch::Tensor dattn_gated(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor len,
                          c10::optional<torch::Tensor> gate, c10::optional<torch::Tensor> part_buf,
                          c10::optional<torch::Tensor> ml_buf, int64_t chunk, double scale) {
  const int Hq = q.size(0), D = q.size(1), Hkv = kc.size(0), Lmax = kc.size(1);
  const int G = Hq / Hkv;
  TORCH_CHECK(q.is_contiguous() && kc.is_contiguous() && vc.is_contiguous() && len.dtype() == torch::kInt64);
  const int S = (Lmax + chunk - 1) / chunk;
  auto part = part_buf.has_value() ? *part_buf : torch::empty({Hq, S, D}, q.options().dtype(torch::kFloat32));
  auto ml = ml_buf.has_value() ? *ml_buf : torch::empty({Hq, S, 2}, q.options().dtype(torch::kFloat32));
  auto out = torch::empty({Hq, D}, q.options());
  const at::cuda::OptionalCUDAGuard guard(q.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid(Hkv, S);
#define DATTN(DD, GG) if (D == DD && G == GG) { dattn_kernel<DD, GG><<<grid, 128, 0, st>>>((const bf16*)q.data_ptr(), (const bf16*)kc.data_ptr(), \
      (const bf16*)vc.data_ptr(), len.data_ptr<int64_t>(), part.data_ptr<float>(), ml.data_ptr<float>(), Lmax, chunk, (float)scale); } else
  DATTN(256, 4) DATTN(128, 2) DATTN(128, 4) DATTN(128, 1) DATTN(64, 2) DATTN(64, 1) { TORCH_CHECK(false, "dattn: unsupported D / G ", D, " ", G); }
  const bf16* gp = gate.has_value() ? (const bf16*)gate->data_ptr() : nullptr;
  dattn_combine_gated<<<Hq, 128, 0, st>>>(part.data_ptr<float>(), ml.data_ptr<float>(), gp, (bf16*)out.data_ptr(), S, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ------------------------------------------------------------------ Single-Launch Small-L Attention (ResidualPredictor L <= 8)
template <int D, int G>
__global__ void __launch_bounds__(32) dattn_tiny_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc,
    bf16* __restrict__ out, int L, int Lmax, float scale) {
  constexpr int E = D / 32;
  const int hk = blockIdx.x, lane = threadIdx.x;
  float qv[G][E], m[G], l[G], acc[G][E];
#pragma unroll
  for (int g = 0; g < G; g++) {
    m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < E; e++) { qv[g][e] = __bfloat162float(q[(hk * G + g) * D + lane * E + e]); acc[g][e] = 0.f; }
  }
  for (int p = 0; p < L; p++) {
    const bf16* kr = kc + ((size_t)hk * Lmax + p) * D + lane * E;
    const bf16* vr = vc + ((size_t)hk * Lmax + p) * D + lane * E;
    float kf[E], vf[E];
#pragma unroll
    for (int e = 0; e < E; e++) { kf[e] = __bfloat162float(kr[e]); vf[e] = __bfloat162float(vr[e]); }
#pragma unroll
    for (int g = 0; g < G; g++) {
      float sdot = 0.f;
#pragma unroll
      for (int e = 0; e < E; e++) sdot = fmaf(qv[g][e], kf[e], sdot);
      sdot = warp_sum(sdot) * scale;
      const float mn = fmaxf(m[g], sdot);
      const float c = expf(m[g] - mn), pe = expf(sdot - mn);
      l[g] = l[g] * c + pe;
#pragma unroll
      for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * c + pe * vf[e];
      m[g] = mn;
    }
  }
#pragma unroll
  for (int g = 0; g < G; g++) {
    const float inv = 1.f / l[g];
    bf16* o = out + (hk * G + g) * D + lane * E;
#pragma unroll
    for (int e = 0; e < E; e++) o[e] = __float2bfloat16_rn(acc[g][e] * inv);
  }
}

torch::Tensor dattn_tiny(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, int64_t L, double scale) {
  const int Hq = q.size(0), D = q.size(1), Hkv = kc.size(0), Lmax = kc.size(1);
  const int G = Hq / Hkv;
  auto out = torch::empty({Hq, D}, q.options());
  const at::cuda::OptionalCUDAGuard guard(q.device());
  auto st = at::cuda::getCurrentCUDAStream();
#define DTINY(DD, GG) if (D == DD && G == GG) { dattn_tiny_kernel<DD, GG><<<Hkv, 32, 0, st>>>((const bf16*)q.data_ptr(), (const bf16*)kc.data_ptr(), (const bf16*)vc.data_ptr(), (bf16*)out.data_ptr(), L, Lmax, (float)scale); } else
  DTINY(128, 2) DTINY(128, 4) DTINY(128, 1) DTINY(64, 2) DTINY(64, 1) DTINY(256, 4) { TORCH_CHECK(false, "dattn_tiny: unsupported D/G ", D, " ", G); }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ------------------------------------------------------------------ Register-Resident Vectorized RMSNorm (int4 loads/stores!)
template <int MODE>
__global__ void __launch_bounds__(256) rmsnorm_vec8_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ res, bf16* __restrict__ hout,
    const bf16* __restrict__ w, bf16* __restrict__ y, int D, float eps) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int vec = tid;
  const size_t base = ((size_t)row * D) >> 3;
  float vf[8];
  float ss = 0.f;
  if (vec * 8 < D) {
    const int4 xv = __ldg(reinterpret_cast<const int4*>(x) + base + vec);
    const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xv);
    if (res) {
      const int4 rv = __ldg(reinterpret_cast<const int4*>(res) + base + vec);
      const __nv_bfloat162* rh = reinterpret_cast<const __nv_bfloat162*>(&rv);
      __align__(16) __nv_bfloat162 hh[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 tx = __bfloat1622float2(xh[i]), tr = __bfloat1622float2(rh[i]);
        float a = rbf(tx.x + tr.x), b = rbf(tx.y + tr.y);
        vf[2*i] = a; vf[2*i+1] = b;
        ss += a * a + b * b;
        hh[i] = __floats2bfloat162_rn(a, b);
      }
      reinterpret_cast<int4*>(hout)[base + vec] = *reinterpret_cast<int4*>(hh);
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 tx = __bfloat1622float2(xh[i]);
        vf[2*i] = tx.x; vf[2*i+1] = tx.y;
        ss += tx.x * tx.x + tx.y * tx.y;
      }
    }
  }
  __shared__ float red[8];
  ss = warp_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float t = tid < (blockDim.x >> 5) ? red[tid] : 0.f;
    t = warp_sum(t);
    if (tid == 0) red[0] = rsqrtf(t / (float)D + eps);
  }
  __syncthreads();
  const float r = red[0];
  if (vec * 8 < D) {
    const int4 wv = __ldg(reinterpret_cast<const int4*>(w) + vec);
    const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wv);
    __align__(16) __nv_bfloat162 yh[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 tw = __bfloat1622float2(wh[i]);
      float a = vf[2*i] * r, b = vf[2*i+1] * r;
      a = MODE == 0 ? a * (1.f + tw.x) : tw.x * rbf(a);
      b = MODE == 0 ? b * (1.f + tw.y) : tw.y * rbf(b);
      yh[i] = __floats2bfloat162_rn(a, b);
    }
    reinterpret_cast<int4*>(y)[base + vec] = *reinterpret_cast<int4*>(yh);
  }
}

template <int MODE>
__global__ void rmsnorm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ res, bf16* __restrict__ hout, const bf16* __restrict__ w,
                               bf16* __restrict__ y, int D, float eps) {
  const int row = blockIdx.x;
  const bf16* xr = x + (size_t)row * D;
  extern __shared__ float buf[];
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float v = __bfloat162float(xr[i]);
    if (res) { v = rbf(v + __bfloat162float(res[(size_t)row * D + i])); hout[(size_t)row * D + i] = __float2bfloat16_rn(v); }
    buf[i] = v; ss += v * v;
  }
  __shared__ float red[32];
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  const float r = rsqrtf(red[0] / D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float wv = __bfloat162float(w[i]);
    float v = buf[i] * r;
    v = MODE == 0 ? v * (1.f + wv) : wv * rbf(v);
    y[(size_t)row * D + i] = __float2bfloat16_rn(v);
  }
}

std::vector<torch::Tensor> rmsnorm(torch::Tensor x, c10::optional<torch::Tensor> res, torch::Tensor w, double eps, int64_t mode) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16);
  const int D = x.size(-1), rows = x.numel() / D;
  auto y = torch::empty_like(x);
  torch::Tensor h;
  if (res.has_value()) { TORCH_CHECK(res->is_contiguous()); h = torch::empty_like(x); }
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const bf16* rp = res.has_value() ? (const bf16*)res->data_ptr() : nullptr;
  bf16* hp = res.has_value() ? (bf16*)h.data_ptr() : nullptr;
  if ((D == 2048 || D == 1024) && ((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)w.data_ptr() & 15) == 0
      && (!rp || ((uintptr_t)rp & 15) == 0)) {
    const int threads = D >> 3;
    if (mode == 0) rmsnorm_vec8_kernel<0><<<rows, threads, 0, st>>>((const bf16*)x.data_ptr(), rp, hp, (const bf16*)w.data_ptr(), (bf16*)y.data_ptr(), D, (float)eps);
    else rmsnorm_vec8_kernel<1><<<rows, threads, 0, st>>>((const bf16*)x.data_ptr(), rp, hp, (const bf16*)w.data_ptr(), (bf16*)y.data_ptr(), D, (float)eps);
  } else {
    const int threads = D >= 1024 ? 256 : 128;
    if (mode == 0) rmsnorm_kernel<0><<<rows, threads, D * 4, st>>>((const bf16*)x.data_ptr(), rp, hp, (const bf16*)w.data_ptr(), (bf16*)y.data_ptr(), D, (float)eps);
    else rmsnorm_kernel<1><<<rows, threads, D * 4, st>>>((const bf16*)x.data_ptr(), rp, hp, (const bf16*)w.data_ptr(), (bf16*)y.data_ptr(), D, (float)eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (res.has_value()) return {y, h};
  return {y};
}

// ------------------------------------------------------------------ rmsnorm_gated / vectorized silu_mul_vec8
__global__ void rmsnorm_gated_kernel(const bf16* __restrict__ x, const bf16* __restrict__ z, int ldz, const bf16* __restrict__ w,
                                     bf16* __restrict__ y, int rows, int D, int zgroup, float eps) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const bf16* xr = x + (size_t)row * D;
  const bf16* zr = z + (size_t)(row / zgroup) * ldz + (row % zgroup) * D;
  float v[8], ss = 0.f;
  const int E = D / 32;
  for (int e = 0; e < E; e++) { v[e] = __bfloat162float(xr[lane * E + e]); ss += v[e] * v[e]; }
  ss = warp_sum(ss);
  const float r = 1.f / sqrtf(ss / D + eps);
  for (int e = 0; e < E; e++) {
    const int i = lane * E + e;
    const float g = __bfloat162float(zr[i]);
    y[(size_t)row * D + i] = __float2bfloat16_rn(v[e] * r * __bfloat162float(w[i]) * g * (1.f / (1.f + expf(-g))));
  }
}

torch::Tensor rmsnorm_gated(torch::Tensor x, torch::Tensor z, int64_t zgroup, torch::Tensor w, double eps) {
  const int D = x.size(-1), rows = x.numel() / D;
  TORCH_CHECK(D % 32 == 0 && D <= 256 && x.is_contiguous() && z.stride(-1) == 1);
  auto y = torch::empty_like(x);
  const at::cuda::OptionalCUDAGuard guard(x.device());
  rmsnorm_gated_kernel<<<(rows + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const bf16*)x.data_ptr(), (const bf16*)z.data_ptr(),
      z.stride(0), (const bf16*)w.data_ptr(), (bf16*)y.data_ptr(), rows, D, zgroup, (float)eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// 128-bit int4 vectorized SiLU*mul (8 bf16 per thread, zero integer division!)
__global__ void __launch_bounds__(64) silu_mul_vec8_kernel(const bf16* __restrict__ gu, bf16* __restrict__ y, int rows, int N8) {
  const int r = blockIdx.y;
  const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c8 >= N8) return;
  const int4* g_ptr = reinterpret_cast<const int4*>(gu) + (size_t)r * (2 * N8) + c8;
  const int4* u_ptr = g_ptr + N8;
  const int4 gv = __ldg(g_ptr);
  const int4 uv = __ldg(u_ptr);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const __nv_bfloat162* uh = reinterpret_cast<const __nv_bfloat162*>(&uv);
  __align__(16) __nv_bfloat162 oh[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 gf = __bfloat1622float2(gh[i]);
    float2 uf = __bfloat1622float2(uh[i]);
    float a0 = rbf(gf.x / (1.f + expf(-gf.x))) * uf.x;
    float a1 = rbf(gf.y / (1.f + expf(-gf.y))) * uf.y;
    oh[i] = __floats2bfloat162_rn(a0, a1);
  }
  reinterpret_cast<int4*>(y)[(size_t)r * N8 + c8] = *reinterpret_cast<int4*>(oh);
}

__global__ void silu_mul_kernel(const bf16* __restrict__ gu, bf16* __restrict__ y, int rows, int N) {
  const int64_t total = (int64_t)rows * N;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t r = i / N, c = i % N;
    const float g = __bfloat162float(gu[r * 2 * N + c]);
    const float u = __bfloat162float(gu[r * 2 * N + N + c]);
    const float a = rbf(g / (1.f + expf(-g)));
    y[i] = __float2bfloat16_rn(a * u);
  }
}

torch::Tensor silu_mul(torch::Tensor gu) {
  TORCH_CHECK(gu.is_contiguous() && gu.dtype() == torch::kBFloat16);
  const int N2 = gu.size(-1), N = N2 / 2, rows = gu.numel() / N2;
  auto sizes = gu.sizes().vec(); sizes.back() = N;
  auto y = torch::empty(sizes, gu.options());
  const at::cuda::OptionalCUDAGuard guard(gu.device());
  auto st = at::cuda::getCurrentCUDAStream();
  if ((N & 7) == 0 && ((uintptr_t)gu.data_ptr() & 15) == 0 && rows <= 65535) {
    const int N8 = N >> 3;
    dim3 grid((N8 + 63) / 64, rows);
    silu_mul_vec8_kernel<<<grid, 64, 0, st>>>((const bf16*)gu.data_ptr(), (bf16*)y.data_ptr(), rows, N8);
  } else {
    const int64_t total = (int64_t)rows * N;
    int blocks = (int)std::min<int64_t>((total + 255) / 256, 4096);
    silu_mul_kernel<<<blocks, 256, 0, st>>>((const bf16*)gu.data_ptr(), (bf16*)y.data_ptr(), rows, N);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv_w8a16", &gemv_w8a16);
  m.def("gemv_w4a16", &gemv_w4a16);
  m.def("expand_w4", &expand_w4);
  m.def("expand_w8", &expand_w8);
  m.def("conv4_gdn_rmsnorm_gated_step", &conv4_gdn_rmsnorm_gated_step);
  m.def("gdn", &gdn);
  m.def("conv4", &conv4);
  m.def("qk_norm_rope_kv", &qk_norm_rope_kv);
  m.def("dattn_gated", &dattn_gated);
  m.def("dattn_single_gated", &dattn_single_gated);
  m.def("dattn_tiny", &dattn_tiny);
  m.def("rmsnorm", &rmsnorm);
  m.def("rmsnorm_gated", &rmsnorm_gated);
  m.def("silu_mul", &silu_mul);
}
