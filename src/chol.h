// Blocked right-looking Cholesky factorization A = L L^T (lower) on the GPU,
// with the trailing updates done by native cublasDsyrk or by the emulated
// oz_dsyrk.
//
// Per block column of width nb: cuSOLVER dpotrf on the diagonal block,
// cublasDtrsm for the panel below it, then the rank-nb update of the lower
// triangle of the trailing matrix. With inv_panel, the panel solve is also
// emulated: X = L11^-1 by cublasDtrsm on the identity (nb x nb), then
// L21 = A21 X^T by oz_dgemm (as GPU libraries do with inverted diagonal
// blocks). The strictly upper triangle of A is not touched.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include "ozaki.h"

#define CUSOLVER_CHECK(x)                                                    \
  do {                                                                       \
    cusolverStatus_t s_ = (x);                                               \
    if (s_ != CUSOLVER_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuSOLVER error %d at %s:%d\n", (int)s_, __FILE__,     \
              __LINE__);                                                     \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

struct CholPlan {
  int n = 0, lda = 0, nb = 0;
  bool emulate = false;      // trailing updates by oz_dsyrk
  bool inv_panel = false;    // panel solve by L11^-1 and oz_dgemm
  OzVariant v = OZ_FUSED_8;  // OZ_HYBRID: Fused-8 (ws) or Fused-CRT (ws2) per call
  int S = 0;                 // slices; 0: oz_choose_slices for every update,
                             // native update when no S <= smax qualifies
  int smax = 0;
  cusolverDnHandle_t sh = nullptr;
  cudaStream_t st = nullptr;  // stream of the cuBLAS handle
  double* work = nullptr;    // dpotrf workspace
  int lwork = 0;
  int* info = nullptr;       // one dpotrf status per block column
  int* hinfo = nullptr;      // its pinned host copy
  double* X = nullptr;       // L11^-1 (inv_panel)
  OzWorkspace ws, ws2;
  // Optional replacements, used for other libraries (extcmp.cu), with lda and
  // the stream of the cuBLAS handle: panel(L11, A21, r, jb) sets
  // A21 = A21 L11^-T, update(A21, A22, r, jb) the lower triangle of
  // A22 -= A21 A21^T.
  std::function<void(const double*, double*, int, int)> panel, update;
};

// Phase times (seconds) and the slice counts of one factorization.
struct CholStats {
  double potrf_s = 0, trsm_s = 0, update_s = 0, probe_s = 0;
  int smin = 0, smax = 0, fallbacks = 0;
  int mod_calls = 0;  // Hybrid: calls that ran Fused-CRT (smin, smax then mix S, N)
};

// enc < 0: default encoding of the variant. smax (S = 0 only) <= the
// variant's limit (10 for Fused-7 and Fused-8, 16 for Pairwise and Levelwise,
// 20 moduli for Fused-CRT; Hybrid uses 10 and 20).
void chol_plan(CholPlan& p, cublasHandle_t h, int n, int lda, int nb, bool emulate,
               OzVariant v = OZ_FUSED_8, int S = 0, int smax = 10, int enc = -1,
               bool inv_panel = false);
void chol_free(CholPlan& p);

// Factors A in place. Like cuBLAS calls, it returns once the work is queued,
// except for one host round trip per update when S is chosen automatically;
// with st, it waits and returns the phase times (events between the phases).
void chol_factor(cublasHandle_t h, CholPlan& p, double* A, CholStats* st = nullptr);

// Waits for the factorization. Returns 0, or j > 0 if the leading minor of
// order j is not positive definite (as LAPACK dpotrf).
int chol_info(CholPlan& p);
