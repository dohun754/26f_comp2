// Fused-7, Fused-8: fused Ozaki GEMM with Turing INT8 mma.sync (m8n8k16).
//
// Each block computes a 64x64 tile of C. Per k-tile it stages all S slices of
// A and B in shared memory and forms every slice pair (s, t) with
// s + t <= S + 1. Pairs of the same level share one INT32 accumulator, which
// stays exact as long as (#pairs) * K * max|product| < 2^31; longer K ranges
// are split into several launches. The epilogue undoes the power-of-two
// scaling and applies alpha/beta, so C is written once and no INT32 buffer is
// needed. For the lower-triangle update (oz_dsyrk), blocks above the diagonal
// exit at once and the diagonal blocks write i >= j only.
//   Fused-7: signed 7-bit slices. Levels are summed in FP64, small weights first
//       (bitwise equal to Levelwise).
//   Fused-8: 8-bit slices, balanced (default) or u8 after an s8 leading slice
//       (ablation). Levels are summed exactly in integer limbs, rounded once.

#include <algorithm>
#include "common.h"
#include "ozaki.h"

int oz_tune = 0;

namespace {

constexpr int BM = 64, BN = 64;  // block tile
constexpr int WARPS_N = 4;       // warps along n, 16 columns each

// Warps along m for MT m8-tiles per warp: MT = 2 gives 16 warps (16x16 per
// warp), MT = 4 gives 8 warps (32x16 per warp, up to 255 registers).
template <int MT>
__host__ __device__ constexpr int threads() { return 32 * (BM / (8 * MT)) * WARPS_N; }

// Byte offset of 16-byte piece h of row r in a [rows][BK] tile. For BK = 32,
// swapping the halves of rows 4..7 (mod 8) makes fragment loads conflict-free.
template <int BK, bool SWZ>
__device__ __forceinline__ int swz(int r, int h) {
  if (BK == 32 && SWZ) return r * BK + ((h ^ ((r >> 2) & 1)) << 4);
  return r * BK + (h << 4);
}

// D += A * B for one m8n8k16 tile; SA / SB select s8 or u8 operands.
template <bool SA, bool SB>
__device__ __forceinline__ void mma(int& c0, int& c1, int a, int b) {
#if __CUDA_ARCH__ >= 750
  if (SA && SB)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  else if (SA)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  else if (SB)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  else
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#endif
}

// Exact sum_l v[l] 2^(8(S-1-l)) of the 8-bit level accumulators, rounded to
// double once (relative error below 2u). Three 64-bit limbs at 2^0, 2^32 and
// 2^64 hold the terms without overflow; carries leave the two low limbs in
// [0, 2^32), and the sum is made non-negative before the conversion.
template <int S>
__device__ __forceinline__ double exact_sum8(const int (&v)[S]) {
  static_assert(S <= 12, "three limbs");
  long long L[3] = {0, 0, 0};
#pragma unroll
  for (int l = 0; l < S; ++l) {
    const int sh = 8 * (S - 1 - l);
    L[sh >> 5] += (long long)v[l] * (1LL << (sh & 31));
  }
  auto carry = [&] {
    L[1] += L[0] >> 32; L[0] &= 0xffffffffLL;
    L[2] += L[1] >> 32; L[1] &= 0xffffffffLL;
  };
  carry();
  const bool neg = L[2] < 0;
  if (neg) { L[0] = -L[0]; L[1] = -L[1]; L[2] = -L[2]; carry(); }
  const unsigned long long lo = ((unsigned long long)L[1] << 32) | (unsigned long long)L[0];
  const double d = fma((double)L[2], 0x1p64, (double)lo);
  return neg ? -d : d;
}

// Largest K per launch (multiple of BK) that keeps every level exact.
int k_per_launch(int S, int enc, int BK) {
  const int lim[] = {OZ_KMAX_EXACT, OZ_KMAX_EXACT_U8, OZ_KMAX_EXACT_B8};
  return std::max(BK, lim[enc] / S / BK * BK);
}

template <int S, int BK, bool DB, int ENC, bool SWZ, bool INTER, int MT>
__global__ void __launch_bounds__(threads<MT>())
fused_kernel(const int8_t* __restrict__ Asl, const int8_t* __restrict__ Bsl, size_t ld,
             int kp, int kt0, int kt1, const int* __restrict__ eA,
             const int* __restrict__ eB, int m, int n, double alpha, double beta,
             double* C, int ldc, bool lower) {
  if (lower && blockIdx.x < blockIdx.y) return;  // BM = BN
  // One stage = [S][BM][BK] slices of A, then [S][BN][BK] of B (slot order).
  // DB: two stages; the next k-tile is written to the idle stage while the
  // current one is read, so each k-tile needs a single barrier.
  extern __shared__ int4 smem[];
  constexpr int THREADS = threads<MT>();
  constexpr int STAGE = S * (BM + BN) * BK;
  constexpr int H = BK / 16;  // 16-byte pieces per row and slice
  int8_t* base = reinterpret_cast<int8_t*>(smem);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int wm = (warp / WARPS_N) * 8 * MT, wn = (warp % WARPS_N) * 16;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;

  // Global -> register staging: rows * S slices * H pieces per operand. In
  // the interleaved layout the S*32 bytes of one row and 32-wide k range are
  // contiguous, and consecutive threads read consecutive 16 B pieces.
  constexpr int CHUNKS = S * BM * H;
  constexpr int PER_T = (CHUNKS + THREADS - 1) / THREADS;
  constexpr int NSTG = (DB && H == 1) ? 2 : 1;  // BK = 16 loads A and B together
  int4 stg[NSTG][PER_T];

  // op 0 = A, op 1 = B
  auto load = [&](int op, int kt) {
    const int8_t* src = op ? Bsl + (size_t)n0 * ld : Asl + (size_t)m0 * ld;
    const int k0 = kt * BK;
#pragma unroll
    for (int q = 0; q < PER_T; ++q) {
      int c = tid + q * THREADS;
      if (c < CHUNKS) {
        int h = c % H, s = (c / H) % S, r = c / (H * S);
        size_t off = INTER ? (size_t)(k0 >> 5) * S * 32 + s * 32 + (k0 & 31)
                           : (size_t)s * kp + k0;
        stg[op * (NSTG - 1)][q] =
            *reinterpret_cast<const int4*>(src + r * ld + off + h * 16);
      }
    }
  };
  auto store = [&](int op, int buf) {
    int8_t* dst = base + buf * STAGE + op * S * BM * BK;
#pragma unroll
    for (int q = 0; q < PER_T; ++q) {
      int c = tid + q * THREADS;
      if (c < CHUNKS) {
        int h = c % H, s = (c / H) % S, r = c / (H * S);
        *reinterpret_cast<int4*>(dst + s * BM * BK + swz<BK, SWZ>(r, h)) =
            stg[op * (NSTG - 1)][q];
      }
    }
  };

  int acc[S][MT][2][2];  // [level][m8 tile][n8 tile][2 values]
#pragma unroll
  for (int l = 0; l < S; ++l)
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[l][i][j][0] = acc[l][i][j][1] = 0;

  // All slice pairs of one k16 step from stage buf.
  auto compute = [&](int buf, int kk) {
    const int8_t* As = base + buf * STAGE;
    const int8_t* Bs = As + S * BM * BK;
    int b[S][2];  // slice t (0-based) is in slot S-1-t
#pragma unroll
    for (int t = 0; t < S; ++t)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        b[t][j] = *reinterpret_cast<const int*>(Bs + (S - 1 - t) * BN * BK +
                                                swz<BK, SWZ>(wn + j * 8 + g, kk) + tig * 4);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      int a[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i)
        a[i] = *reinterpret_cast<const int*>(As + s * BM * BK +
                                             swz<BK, SWZ>(wm + i * 8 + g, kk) + tig * 4);
#pragma unroll
      for (int t = 0; t < S - s; ++t)
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int& c0 = acc[s + t][i][j][0];
            int& c1 = acc[s + t][i][j][1];
            if (ENC != OZ_ENC_U8 || (s == 0 && t == 0)) mma<true, true>(c0, c1, a[i], b[t][j]);
            else if (s == 0) mma<true, false>(c0, c1, a[i], b[t][j]);
            else if (t == 0) mma<false, true>(c0, c1, a[i], b[t][j]);
            else mma<false, false>(c0, c1, a[i], b[t][j]);
          }
    }
  };

  load(0, kt0); store(0, 0);
  load(1, kt0); store(1, 0);
  __syncthreads();
  for (int kt = kt0; kt < kt1; ++kt) {
    const bool next = kt + 1 < kt1;
    const int cur = (kt - kt0) & 1;
    if (DB && H == 2) {
      if (next) load(0, kt + 1);
      compute(cur, 0);
      if (next) { store(0, cur ^ 1); load(1, kt + 1); }
      compute(cur, 1);
      if (next) store(1, cur ^ 1);
      __syncthreads();
    } else if (DB) {
      if (next) { load(0, kt + 1); load(1, kt + 1); }
      compute(cur, 0);
      if (next) { store(0, cur ^ 1); store(1, cur ^ 1); }
      __syncthreads();
    } else {
#pragma unroll
      for (int kk = 0; kk < H; ++kk) compute(0, kk);
      __syncthreads();
      if (next) {
        load(0, kt + 1); store(0, 0);
        load(1, kt + 1); store(1, 0);
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        int row = m0 + wm + i * 8 + g, col = n0 + wn + j * 8 + tig * 2 + c;
        if (row >= m || col >= n || (lower && row < col)) continue;
        double r;
        if (ENC != OZ_ENC_S7) {
          // Level l (0-based) has weight 2^(-14-8l) (u8) or 2^(-12-8l) (balanced).
          int v[S];
#pragma unroll
          for (int l = 0; l < S; ++l) v[l] = acc[l][i][j][c];
          const int e0 = (ENC == OZ_ENC_U8 ? -14 : -12) - 8 * (S - 1);
          r = alpha * ldexp(exact_sum8<S>(v), eA[row] + eB[col] + e0);
        } else {
          // Level l has weight 2^(-7(l+2)), built from its exponent bits.
          double d = 0.0;
#pragma unroll
          for (int l = S - 1; l >= 0; --l)
            d += (double)acc[l][i][j][c] *
                 __longlong_as_double((long long)(1023 - 7 * (l + 2)) << 52);
          r = alpha * ldexp(d, eA[row] + eB[col]);
        }
        double* p = C + row + (size_t)col * ldc;
        *p = (beta == 0.0) ? r : r + beta * *p;
      }
}

template <int S, int BK, bool DB, int ENC, bool SWZ, bool INTER, int MT>
void launch(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
            bool lower, cudaStream_t st) {
  auto kern = fused_kernel<S, BK, DB, ENC, SWZ, INTER, MT>;
  static_assert(!DB || 2 * S * (BM + BN) * BK <= 65536, "shared memory");
  const size_t smem = (size_t)(DB ? 2 : 1) * S * (BM + BN) * BK;
  CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  (int)smem));
  const int ktiles = ws.kp / BK;
  const int kt_chunk = k_per_launch(S, ENC, BK) / BK;
  dim3 grid(ws.mp / BM, ws.np / BN);
  for (int kt = 0; kt < ktiles; kt += kt_chunk) {
    int kt1 = std::min(ktiles, kt + kt_chunk);
    kern<<<grid, threads<MT>(), smem, st>>>(ws.Asl, ws.Bsl, ws.ld, ws.kp, kt, kt1, ws.eA,
                                            ws.eB, ws.m, ws.n, alpha,
                                            kt == 0 ? beta : 1.0, C, ldc, lower);
  }
  CUDA_CHECK(cudaGetLastError());
}

// Kernel shape for S slices: BK, stages and warp tile (see oz_tune).
// Up to S = 8: BK = 32, two stages (64 KB together at S = 8), 16 warps.
// Above: 8 warps (32x16 per warp; no register spills in Fused-8) with BK = 32
// and one stage, because two stages would exceed the 64 KB of shared memory.
struct Shape { int bk, mt; };
Shape shape(int S) {
  if (S <= 8) return {32, (oz_tune & 256) ? 4 : 2};
  return {(oz_tune & 16) ? 16 : 32, (oz_tune & 128) ? 2 : 4};
}

template <int S, int ENC>
void dispatch(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
              bool lower, cudaStream_t st) {
  if constexpr (S == 8 && ENC == OZ_ENC_S7) {
    if (!ws.inter) return launch<8, 32, true, ENC, true, false, 2>(ws, alpha, beta, C, ldc, lower, st);
    if (oz_tune & 1) return launch<8, 32, true, ENC, false, true, 2>(ws, alpha, beta, C, ldc, lower, st);
    if (oz_tune & 2) return launch<8, 32, false, ENC, true, true, 2>(ws, alpha, beta, C, ldc, lower, st);
  }
  if (!ws.inter) { fprintf(stderr, "plain layout: fused-7, S = 8 only\n"); exit(1); }
  const Shape sh = shape(S);
  if constexpr (S <= 8) {
    if constexpr (S >= 6)
      if (sh.mt == 4) return launch<S, 32, true, ENC, true, true, 4>(ws, alpha, beta, C, ldc, lower, st);
    launch<S, 32, true, ENC, true, true, 2>(ws, alpha, beta, C, ldc, lower, st);
  } else {
    // BK = 32 with one stage, or BK = 16 with two stages; 8 or 16 warps.
    if (sh.bk == 32 && sh.mt == 4) launch<S, 32, false, ENC, true, true, 4>(ws, alpha, beta, C, ldc, lower, st);
    else if (sh.bk == 32) launch<S, 32, false, ENC, true, true, 2>(ws, alpha, beta, C, ldc, lower, st);
    else if (sh.mt == 4) launch<S, 16, true, ENC, true, true, 4>(ws, alpha, beta, C, ldc, lower, st);
    else launch<S, 16, true, ENC, true, true, 2>(ws, alpha, beta, C, ldc, lower, st);
  }
}

template <int ENC>
void dispatch_s(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
                bool lower, cudaStream_t st) {
  switch (ws.S) {
    case 3: dispatch<3, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 4: dispatch<4, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 5: dispatch<5, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 6: dispatch<6, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 7: dispatch<7, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 8: dispatch<8, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 9: dispatch<9, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    case 10: dispatch<10, ENC>(ws, alpha, beta, C, ldc, lower, st); break;
    default: fprintf(stderr, "fused-7/fused-8 support S in [3,10]\n"); exit(1);
  }
}

}  // namespace

int oz_k_chunks(const OzWorkspace& ws, OzVariant v) {
  if (v == OZ_FUSED_CRT) return (ws.kp + OZ_MOD_KCHUNK - 1) / OZ_MOD_KCHUNK;
  if (v != OZ_FUSED_7 && v != OZ_FUSED_8) return 1;
  int K = k_per_launch(ws.S, ws.enc, shape(ws.S).bk);
  return (ws.kp + K - 1) / K;
}

void oz_fused(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
              bool lower, cudaStream_t st) {
  int dev, major, minor;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  if (major * 10 + minor < 75) {
    fprintf(stderr, "fused-7/fused-8 need INT8 mma.sync (sm_75 or newer)\n");
    exit(1);
  }
  if (ws.enc == OZ_ENC_B8) dispatch_s<OZ_ENC_B8>(ws, alpha, beta, C, ldc, lower, st);
  else if (ws.enc == OZ_ENC_U8) dispatch_s<OZ_ENC_U8>(ws, alpha, beta, C, ldc, lower, st);
  else dispatch_s<OZ_ENC_S7>(ws, alpha, beta, C, ldc, lower, st);
}
