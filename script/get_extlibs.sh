#!/bin/bash
# Download and build the libraries of the comparison (src/extcmp.cu) into
# ext/, at fixed commits, for the TITAN RTX (sm_75), then build bin/extcmp_*:
#   ozIMMU (MIT): Ozaki scheme I on cuBLAS INT8 GEMMs, with its submodule cutf;
#     three flavours: orig, ef and h (patches src_errfree_sum and
#     src_nearest_split+errfree_sum of accelerator_for_ozIMMU, MIT).
#     cublas.cu, which redefines the cuBLAS entry points for LD_PRELOAD use,
#     is left out (src/ozimmu_nohook.cu replaces its two helpers).
#   GEMMul8 (MIT): Ozaki scheme II, INT8 backend, gemm, syrk and trsm only.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -c 16 -J extbuild -t 60 bash script/get_extlibs.sh
set -e
cd "$(dirname "$0")/.."
CUDA=${CUDA:-/usr/local/cuda}
SM=${SM:-75}
OZIMMU=08eea9231729d54dbfd92955f2cbfc21ec236856
CUTF=c28c2025a5f3419661ce9cc632e3139a71b6f382
ACCEL=d6462fe479c000b17364b0a7fdce9980a976ac65
GEMMUL8=acf36bbfa6fc5b556eb7e5fe11ad6c72b0fdb098
mkdir -p ext
cd ext

# $1 repository, $2 commit, $3 directory
fetch() {
  [ -d "$3" ] || git clone -q "https://github.com/$1" "$3"
  git -C "$3" checkout -q "$2"
  echo "$3 $(git -C "$3" log -1 --format='%H %cs')"
}
fetch enp1s0/ozIMMU $OZIMMU ozIMMU_src
fetch enp1s0/cutf $CUTF cutf
fetch RIKEN-RCCS/accelerator_for_ozIMMU $ACCEL accelerator_for_ozIMMU
fetch RIKEN-RCCS/GEMMul8 $GEMMUL8 gemmul8

# ozIMMU: $1 flavour, $2 patch directory (empty for the original)
build_ozimmu() {
  local d=ozimmu/$1
  mkdir -p $d/src $d/obj
  cp ozIMMU_src/src/*.cu ozIMMU_src/src/*.hpp $d/src/
  [ -z "$2" ] || cp accelerator_for_ozIMMU/$2/* $d/src/
  for f in handle config split gemm cublas_helper culip; do
    $CUDA/bin/nvcc -std=c++17 -O3 -arch=sm_$SM -IozIMMU_src/include -I$d/src -Icutf/include \
      -c $d/src/$f.cu -o $d/obj/$f.o &
  done
  wait
  ar rcs $d/libozimmu.a $d/obj/*.o
}
mkdir -p ozimmu/include
cp -r ozIMMU_src/include/ozimmu ozimmu/include/
build_ozimmu orig "" > ozimmu_build.log 2>&1
build_ozimmu ef src_errfree_sum >> ozimmu_build.log 2>&1
build_ozimmu h src_nearest_split+errfree_sum >> ozimmu_build.log 2>&1
ls -l ozimmu/*/libozimmu.a

make -C gemmul8 -j"$(nproc)" CUDA_PATH=$CUDA GPU_ARCH=$SM OPS="gemm syrk trsm" \
  OZ2_BACKENDS=INT8 PROFILE=off > gemmul8_build.log 2>&1
ls -l gemmul8/lib

cd ..
make -C src ext
