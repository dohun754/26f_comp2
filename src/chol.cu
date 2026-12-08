// Blocked Cholesky with native or emulated trailing updates (see chol.h).

#include <algorithm>
#include <vector>
#include "chol.h"
#include "common.h"

// X = I (n x n)
__global__ void identity(double* X, int n) {
  size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (idx < (size_t)n * n) X[idx] = (idx % n == idx / n) ? 1.0 : 0.0;
}

// Variant, workspace and slices (moduli for Fused-CRT) of A op(B): fixed, or by
// the a priori bound (S = 0: none qualifies).
struct Pick {
  OzVariant v;
  OzWorkspace* ws;
  int S;
};
static Pick choose(cublasHandle_t h, CholPlan& p, const double* A, int lda, const double* B,
                   int ldb, int m, int n, int k) {
  oz_reshape(p.ws, m, n, k);
  if (p.v == OZ_HYBRID) {
    oz_reshape(p.ws2, m, n, k);
    int S;
    const OzVariant v = oz_choose_scheme(h, p.ws, p.ws2, A, lda, B, ldb, &S, CUBLAS_OP_T);
    return {v, v == OZ_FUSED_CRT ? &p.ws2 : &p.ws, S};
  }
  const int S = p.S ? p.S
              : p.v == OZ_FUSED_CRT ? oz_choose_moduli(h, p.ws, A, lda, B, ldb, p.smax, CUBLAS_OP_T)
                                     : oz_choose_slices(h, p.ws, A, lda, B, ldb, p.smax, CUBLAS_OP_T);
  return {p.v, &p.ws, S};
}

void chol_plan(CholPlan& p, cublasHandle_t h, int n, int lda, int nb, bool emulate,
               OzVariant v, int S, int smax, int enc, bool inv_panel) {
  p.n = n; p.lda = lda; p.nb = std::min(nb, n);
  p.emulate = emulate; p.inv_panel = emulate && inv_panel;
  p.v = v; p.S = S; p.smax = smax;
  CUBLAS_CHECK(cublasGetStream(h, &p.st));
  CUSOLVER_CHECK(cusolverDnCreate(&p.sh));
  CUSOLVER_CHECK(cusolverDnSetStream(p.sh, p.st));
  const int steps = (n + p.nb - 1) / p.nb;
  CUDA_CHECK(cudaMalloc(&p.info, steps * sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&p.hinfo, steps * sizeof(int)));
  // The largest trailing update is (n - nb) x (n - nb) with k = nb.
  if (emulate && v == OZ_HYBRID) {
    oz_alloc(p.ws, n, n, p.nb, 10, OZ_FUSED_8);
    oz_alloc(p.ws2, n, n, p.nb, OZ_NMAX_MOD, OZ_FUSED_CRT);
  } else if (emulate) {
    oz_alloc(p.ws, n, n, p.nb, S ? S : smax, v, enc);
  }
  if (p.inv_panel) CUDA_CHECK(cudaMalloc(&p.X, (size_t)p.nb * p.nb * sizeof(double)));
}

void chol_free(CholPlan& p) {
  cusolverDnDestroy(p.sh);
  cudaFree(p.work);
  cudaFree(p.info);
  cudaFreeHost(p.hinfo);
  cudaFree(p.X);
  if (p.emulate) oz_free(p.ws);
  if (p.ws2.Asl) oz_free(p.ws2);
  p = CholPlan();
}

void chol_factor(cublasHandle_t h, CholPlan& p, double* A, CholStats* st) {
  cudaStream_t s = p.st;
  const int n = p.n, lda = p.lda, nb = p.nb, steps = (n + nb - 1) / nb;
  if (!p.work) {  // first call: dpotrf workspace for the diagonal blocks
    CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(p.sh, CUBLAS_FILL_MODE_LOWER, nb, A, lda,
                                               &p.lwork));
    CUDA_CHECK(cudaMalloc(&p.work, std::max(p.lwork, 1) * sizeof(double)));
  }
  // Events before potrf, trsm, slice choice, update and after the update.
  std::vector<cudaEvent_t> ev(st ? 5 * steps : 0);
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  auto mark = [&](int b, int q) { if (st) CUDA_CHECK(cudaEventRecord(ev[5 * b + q], s)); };
  std::vector<int> used;  // slices per emulated call, 0 for a native fallback
  int mod_calls = 0;
  const double one = 1.0, minus = -1.0;
  for (int b = 0; b < steps; ++b) {
    const int j = b * nb, jb = std::min(nb, n - j), r = n - j - jb;
    double* Ajj = A + j + (size_t)j * lda;
    double* A21 = Ajj + jb;
    double* A22 = A21 + (size_t)jb * lda;
    mark(b, 0);
    CUSOLVER_CHECK(cusolverDnDpotrf(p.sh, CUBLAS_FILL_MODE_LOWER, jb, Ajj, lda, p.work,
                                    p.lwork, p.info + b));
    mark(b, 1);
    int St = 0;  // slices of the panel solve (inv_panel)
    if (r > 0 && p.inv_panel) {
      // X = L11^-1, then L21 = A21 X^T in place: oz_dgemm reads A21 into its
      // slices before the products write C.
      identity<<<(jb * jb + 255) / 256, 256, 0, s>>>(p.X, jb);
      CUBLAS_CHECK(cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                               CUBLAS_DIAG_NON_UNIT, jb, jb, &one, Ajj, lda, p.X, jb));
      const Pick pk = choose(h, p, A21, lda, p.X, jb, r, jb, jb);
      St = pk.S;
      if (St) {
        oz_set_slices(*pk.ws, St);
        oz_dgemm(h, pk.v, *pk.ws, 1.0, A21, lda, p.X, jb, 0.0, A21, lda, CUBLAS_OP_T);
        mod_calls += p.v == OZ_HYBRID && pk.v == OZ_FUSED_CRT;
      }
      used.push_back(St);
    }
    if (r > 0 && St == 0) {  // L21 = A21 L11^-T
      if (p.panel)
        p.panel(Ajj, A21, r, jb);
      else
        CUBLAS_CHECK(cublasDtrsm(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                                 CUBLAS_DIAG_NON_UNIT, r, jb, &one, Ajj, lda, A21, lda));
    }
    mark(b, 2);
    Pick pk{p.v, &p.ws, p.S};
    if (r > 0 && p.emulate) pk = choose(h, p, A21, lda, A21, lda, r, r, jb);
    const int S = pk.S;
    mark(b, 3);
    if (r > 0) {  // A22 -= L21 L21^T (lower triangle)
      if (p.update) {
        p.update(A21, A22, r, jb);
      } else if (p.emulate && S > 0) {
        oz_set_slices(*pk.ws, S);
        oz_dsyrk(h, pk.v, *pk.ws, -1.0, A21, lda, 1.0, A22, lda);
        mod_calls += p.v == OZ_HYBRID && pk.v == OZ_FUSED_CRT;
      } else {
        CUBLAS_CHECK(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, r, jb, &minus, A21,
                                 lda, &one, A22, lda));
      }
      if (p.emulate) used.push_back(S);
    }
    mark(b, 4);
  }
  CUDA_CHECK(cudaMemcpyAsync(p.hinfo, p.info, steps * sizeof(int), cudaMemcpyDeviceToHost,
                             s));
  if (st) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    *st = CholStats();
    double* phase[4] = {&st->potrf_s, &st->trsm_s, &st->probe_s, &st->update_s};
    for (int b = 0; b < steps; ++b)
      for (int q = 0; q < 4; ++q) {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[5 * b + q], ev[5 * b + q + 1]));
        *phase[q] += ms * 1e-3;
      }
    st->mod_calls = mod_calls;
    for (int S : used) {
      if (S == 0) { ++st->fallbacks; continue; }
      st->smin = st->smin ? std::min(st->smin, S) : S;
      st->smax = std::max(st->smax, S);
    }
  }
  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
}

int chol_info(CholPlan& p) {
  CUDA_CHECK(cudaStreamSynchronize(p.st));
  for (int b = 0; b < (p.n + p.nb - 1) / p.nb; ++b)
    if (p.hinfo[b] > 0) return b * p.nb + p.hinfo[b];
  return 0;
}
