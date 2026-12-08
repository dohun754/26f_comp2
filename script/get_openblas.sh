#!/bin/bash
# Download and build OpenBLAS (host DGEMM and Cholesky baseline) into
# ext/openblas.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -c 32 -J blasbuild -t 30 bash script/get_openblas.sh
set -e
cd "$(dirname "$0")/.."
V=0.3.34
mkdir -p ext
cd ext
[ -f OpenBLAS-$V.tar.gz ] || curl -sSL -o OpenBLAS-$V.tar.gz \
  https://github.com/OpenMathLib/OpenBLAS/releases/download/v$V/OpenBLAS-$V.tar.gz
tar xzf OpenBLAS-$V.tar.gz
# Xeon Silver 4216 (Cascade Lake, AVX-512). OpenMP threading, BLAS and
# LAPACK (LAPACKE_dpotrf for the Cholesky baseline; needs gfortran).
make -C OpenBLAS-$V -j"$(nproc)" USE_OPENMP=1 TARGET=SKYLAKEX NUM_THREADS=64 \
  > build.log 2>&1
make -C OpenBLAS-$V PREFIX="$PWD/openblas" install >> build.log 2>&1
ls openblas/lib
