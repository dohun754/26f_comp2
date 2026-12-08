// Time of the automatic choices alone (no products), with the choice made.
// Build against a source directory D:
//   nvcc -O3 -std=c++17 -arch=sm_70 -I D probe_bench.cu D/ozaki.cu D/ozaki_fused.cu
//        D/ozaki_mod.cu D/testutil.cu -lcublas -Xcompiler -fopenmp
#include <cstdio>
#include "common.h"
#include "ozaki.h"
#include "testutil.h"

int main(int argc, char** argv) {
  const int only = argc > 1 ? atoi(argv[1]) : -1;  // one case
  int idx = -1;
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  struct Case { int m, n, k; bool sym; double phi; };
  const Case cases[] = {{8192, 8192, 512, false, 0.5}, {8192, 8192, 8192, false, 0.5},
                        {8192, 8192, 512, true, 0.5},  {15872, 15872, 512, true, 0.5},
                        {4096, 4096, 4096, false, 4.0}, {2048, 2048, 512, true, 0.5}};
  printf("m,n,k,sym,phi,slices_ms,S4,moduli_ms,N5,scheme_ms,v,S\n");
  for (const Case& c : cases) {
    if (++idx != only && only >= 0) continue;
    Problem p(c.m, c.sym ? c.m : c.n, c.k, c.phi, 1234, false, h);
    const double* B = c.sym ? p.A : p.B;
    const int ldb = c.sym ? c.m : c.k;
    const cublasOperation_t op = c.sym ? CUBLAS_OP_T : CUBLAS_OP_N;
    OzWorkspace w4, w5;
    oz_alloc(w4, c.m, c.n, c.k, 10, OZ_FUSED_8);
    oz_alloc(w5, c.m, c.n, c.k, OZ_NMAX_MOD, OZ_FUSED_CRT);
    int s4 = 0, n5 = 0, s6 = 0;
    OzVariant v6 = OZ_FUSED_8;
    const double t4 = time_gpu([&] { s4 = oz_choose_slices(h, w4, p.A, c.m, B, ldb, 10, op); },
                               0.3, 30);
    const double t5 = time_gpu(
        [&] { n5 = oz_choose_moduli(h, w5, p.A, c.m, B, ldb, OZ_NMAX_MOD, op); }, 0.3, 30);
    const double t6 = time_gpu(
        [&] { v6 = oz_choose_scheme(h, w4, w5, p.A, c.m, B, ldb, &s6, op); }, 0.3, 30);
    printf("%d,%d,%d,%d,%.1f,%.3f,%d,%.3f,%d,%.3f,%d,%d\n", c.m, c.n, c.k, c.sym, c.phi,
           1e3 * t4, s4, 1e3 * t5, n5, 1e3 * t6, (int)v6, s6);
    fflush(stdout);
    oz_free(w4);
    oz_free(w5);
  }
  return 0;
}
