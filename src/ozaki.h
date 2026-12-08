// FP64 GEMM emulation with the Ozaki scheme on INT8 Tensor Cores.
//
// C = alpha * A * op(B) + beta * C, column-major, op(B) = B or B^T (like
// cublasDgemm with CUBLAS_OP_N for A), and the lower-triangle update
// C = alpha * A * A^T + beta * C (like cublasDsyrk).
//
// A is scaled per row and op(B) per column by a power of two, then cut into S
// INT8 slices: 7-bit signed digits (7S bits), or balanced 8-bit digits
// rounded to nearest (8S-2 bits plus rounding). Slice products are exact in
// INT32, so the only errors are the dropped tail of the slices and the final
// summation.
//
// Fused-CRT (Ozaki scheme II) keeps the same interface with S = N moduli: the
// scaled and truncated integer matrices are represented by their residues
// modulo N pairwise coprime moduli <= 256, so N INT8 products replace the
// S(S+1)/2 slice pairs (see ozaki_mod.cu).
#pragma once

#include <cstdint>
#include <cublas_v2.h>

enum OzVariant {
  OZ_PAIRWISE = 1,   // one cuBLAS INT8 GEMM per slice pair
  OZ_LEVELWISE = 2,  // pairs of one level concatenated along k: S GEMMs
  OZ_FUSED_7 = 3,    // custom mma.sync kernel, all levels + epilogue fused
  OZ_FUSED_8 = 4,    // as Fused-7 with 8-bit slices and an exact integer epilogue
  OZ_FUSED_CRT = 5,  // Ozaki-II: one residue product per modulus, CRT in the epilogue
  OZ_HYBRID = 6      // callers only: Fused-8 or Fused-CRT per call (oz_choose_scheme)
};

// Names of the variants (report, command line and output of the drivers).
// The drivers also take the numbers 1 ... 6, written v1 ... v6 in the data
// recorded before the variants were named.
inline const char* oz_variant_name(int v) {
  static const char* const names[] = {"pairwise", "levelwise", "fused-7",
                                      "fused-8",  "fused-crt", "hybrid"};
  return v >= 1 && v <= 6 ? names[v - 1] : "?";
}

// Slice encodings. Fused-7 uses S7, Fused-8 B8 (U8 with oz_tune bit 64),
// Pairwise and Levelwise S7 (default) or B8, Fused-CRT MOD.
enum OzEnc {
  OZ_ENC_S7 = 0,  // 7-bit magnitude with the sign of x, truncated toward zero
  OZ_ENC_U8 = 1,  // floor(x 2^(7-e)) in [-128,127], then u8 bytes (truncated)
  OZ_ENC_B8 = 2,  // round(x 2^(6+8(S-1)-e)) in balanced base 256: leading
                  // digit in [-64,64], others in [-128,127]
  OZ_ENC_MOD = 3  // trunc(x 2^s) modulo p_1..p_S, centred (Fused-CRT)
};

// Most moduli of Fused-CRT (the list of GEMMul8: 256, 255, 253, ..., 173).
constexpr int OZ_NMAX_MOD = 20;
// Fused-CRT splits k into launches of at most this many (summed into C in FP64):
// short-lived blocks keep the tiles they share in L2.
constexpr int OZ_MOD_KCHUNK = 2048;

// Exponent (eA, eB, nA, nB) of all-zero rows/columns. Any slice of such a row is 0.
constexpr int OZ_EZERO = -100000;
// The minima over the bound GEMM of the slice choice run on at most this
// many column strides (blocks per column of 256 rows), one atomic per block.
constexpr int OZ_MIN_COLS = 128;

// Slice storage. Row i of A (column j of op(B)) starts at i*ld (j*ld) with
// ld = Smax*kp (oz_tune bit 8 adds 64 bytes; five runs showed no gain).
//   plain (Pairwise, Levelwise): [A_1 | A_2 | ... | A_S] and [B_S | ... | B_1],
//                    each kp long, so the slices of one level form one K range;
//   interleaved (Fused-7, Fused-8): per 32-wide k-tile, the S slices are
//                    adjacent (256 B for S = 8), so a k-tile of a row is one
//                    segment.
// Buffers are sized for Smax slices and the allocated m, n, k; oz_set_slices
// and oz_reshape may lower S and the problem size afterwards.
struct OzWorkspace {
  int S = 0, Smax = 0, m = 0, n = 0, k = 0;
  int mp = 0, np = 0, kp = 0;   // padded sizes
  int mpmax = 0, npmax = 0, kpmax = 0;  // allocated padded sizes
  size_t ld = 0;                // bytes between rows of Asl / columns of Bsl
  bool inter = false;           // interleaved layout (Fused-7, Fused-8)
  int enc = OZ_ENC_S7;          // slice encoding (OzEnc)
  int8_t* Asl = nullptr;        // mp rows of A slices
  int8_t* Bsl = nullptr;        // np columns of B slices (slot S-t holds B_t)
  int* eA = nullptr;            // row exponents of A
  int* eB = nullptr;            // column exponents of B
  int32_t* P = nullptr;         // INT32 GEMM output (Pairwise, Levelwise, slice choice)
  double* acc = nullptr;        // FP64 accumulator (Pairwise, Levelwise)
  // Fused-CRT: residue r of modulus q at slot q (plain layout); nA, nB bound the
  // 2-norms of the rows of A and the columns of op(B) by 2^nA, 2^nB, and lA,
  // lB their 1-norms by lA 2^eA, lB 2^eB; symB: op(B) = A^T (oz_dsyrk), whose
  // residues are those of A.
  int* nA = nullptr;
  int* nB = nullptr;
  float* lA = nullptr;
  float* lB = nullptr;
  bool symB = false;
  // Fused-CRT: the operands whose eA, nA, lA, eB, nB, lB oz_choose_moduli left; the
  // next split of the same operands and shape uses them once.
  const double* stA = nullptr;
  const double* stB = nullptr;
  int st_lda = 0, st_ldb = 0, st_m = 0, st_n = 0, st_k = 0;
  bool st_tb = false;
};

// Allocates the workspace for one problem size and up to S slices. enc < 0
// picks the default encoding of the variant (see OzEnc).
void oz_alloc(OzWorkspace& ws, int m, int n, int k, int S, OzVariant v, int enc = -1);
void oz_free(OzWorkspace& ws);
void oz_set_slices(OzWorkspace& ws, int S);  // 1 <= S <= ws.Smax
// Smaller problem in the same buffers, e.g. the shrinking trailing updates
// of a blocked factorization (padded sizes within the allocated ones).
void oz_reshape(OzWorkspace& ws, int m, int n, int k);

// Smallest S whose a priori truncation bound is at most k u (|A||B|)_ij for
// every entry, i.e. the native DGEMM error bound. (|A||B|)_ij is bounded from
// below by one FP16 Tensor Core GEMM of the scaled |A| and |B|. Returns 0
// when no S <= smax qualifies (the caller then uses native DGEMM), and
// min(3, smax) when A or B is all zero (any S is then exact).
int oz_choose_slices(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                     const double* B, int ldb, int smax,
                     cublasOperation_t opB = CUBLAS_OP_N);

// Fused-CRT: smallest number of moduli N <= nmax whose a priori bound meets
// the same condition (same FP16 lower bound of |A||B|); 0 if none. ws must be
// a Fused-CRT workspace.
int oz_choose_moduli(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                     const double* B, int ldb, int nmax,
                     cublasOperation_t opB = CUBLAS_OP_N);

// Ozaki-I (Fused-8, S <= w8.Smax) or Ozaki-II (Fused-CRT, N <= wc.Smax),
// whichever meets the bound of oz_choose_slices / oz_choose_moduli with the
// smaller predicted time (oz_predict_seconds); one probe serves both.
// Returns OZ_FUSED_8 or OZ_FUSED_CRT with *S slices or moduli, or *S = 0 if
// neither qualifies.
// w8 is a Fused-8 and wc a Fused-CRT workspace of the problem size.
OzVariant oz_choose_scheme(cublasHandle_t h, OzWorkspace& w8, OzWorkspace& wc,
                           const double* A, int lda, const double* B, int ldb, int* S,
                           cublasOperation_t opB = CUBLAS_OP_N);
// Time model of Fused-8 (S slices) and Fused-CRT (S moduli): m n (a + b P k),
// P INT8 products, fitted on the TITAN RTX.
double oz_predict_seconds(OzVariant v, int S, int m, int n, int k);

// Fused-CRT constants: modulus q (0-based) and the scaling exponent Q of N
// moduli (rows and columns are scaled to 2-norm <= 2^Q, with 2^(2Q+1) <= M).
int oz_modulus(int q);
int oz_mod_bits(int N);

// Number of separate k ranges (kernel launches) of the fused variants; 1 for
// Pairwise and Levelwise.
int oz_k_chunks(const OzWorkspace& ws, OzVariant v);

// Byte offset of slot s (0-based) of element k-index j inside one row.
inline size_t oz_slot_offset(const OzWorkspace& ws, int s, int j) {
  return ws.inter ? (size_t)(j >> 5) * ws.S * 32 + s * 32 + (j & 31)
                  : (size_t)s * ws.kp + j;
}

// Slicing only (exposed for tests and for timing breakdowns). With
// opB = CUBLAS_OP_T, B is stored n x k and op(B) = B^T.
void oz_split(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
              cudaStream_t st, cublasOperation_t opB = CUBLAS_OP_N);

// Full emulated DGEMM. Calls oz_split, then the products for the variant.
void oz_dgemm(cublasHandle_t h, OzVariant v, OzWorkspace& ws, double alpha,
              const double* A, int lda, const double* B, int ldb, double beta,
              double* C, int ldc, cublasOperation_t opB = CUBLAS_OP_N);

// Lower triangle of C = alpha * A * A^T + beta * C with A of size n x k
// (ws.m = ws.n = n); the strictly upper triangle of C is not touched. The
// fused kernels skip the blocks above the diagonal.
void oz_dsyrk(cublasHandle_t h, OzVariant v, OzWorkspace& ws, double alpha,
              const double* A, int lda, double beta, double* C, int ldc);

// Timing breakdown switch: bit 0 skips slicing, bit 1 skips the FP64
// accumulation (Pairwise, Levelwise). The result is wrong when set; for
// profiling only.
extern int oz_debug_skip;

// Ablation switches (read by oz_alloc and oz_dgemm):
//   1 no shared-memory swizzle      2 single buffer     4 plain slice layout
//   8 row stride padded by 64 B (all variants)          16 BK = 16, two stages for S >= 9
//   32 INT8 (leading 7 bits) lower bound in oz_choose_slices
//   64 u8 instead of balanced slices in Fused-8   128 16 warps for S >= 9
//   256 8 warps for 6 <= S <= 8
//   512 x c (c = 1..7, bits 9-11) Fused-CRT row stride padded by 128 (c - 1)
//   bytes
//   (default 384)
// Bits 1, 2 and 4 apply to Fused-7 with S = 8 only.
extern int oz_tune;

// Inner dimension up to which one INT8 GEMM is exact in INT32 (K * 127^2 <
// 2^31 holds up to K = 133144; the limit is kept one below).
constexpr int OZ_KMAX_EXACT = 133143;
// Same for u8 x u8 products (K * 255^2 < 2^31) and balanced digits (K * 128^2,
// also the centred residues of Fused-CRT).
constexpr int OZ_KMAX_EXACT_U8 = 33025;
constexpr int OZ_KMAX_EXACT_B8 = 131071;
