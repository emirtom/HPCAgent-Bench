#!/bin/bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the libraries the harness's generated C references link and the student cluster lacks, into your own
# $PIPELINE_ROOT/opt, once: OpenBLAS (BLAS, CBLAS, LAPACK, LAPACKE) and FFTW in double and single precision.
# gpu_run.sh puts every $PIPELINE_ROOT/opt/*/lib on PKG_CONFIG_PATH and LD_LIBRARY_PATH; api_campaign.py's preflight
# refuses to run without them (docs/triton_pipeline/known-issues/no-openblas-student-cluster.md).
#
#   build_libs.sh      from your machine: one GPU job (3 CPUs, about 25 minutes); a library already built is kept
#
# It runs in a GPU job, not on the login node: the job's node is the CPU the libraries run on (OpenBLAS picks its
# kernels for it), and a GPU job gets 3 CPUs (-c is refused). Every 5060 Ti node has the same CPU.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
source "$here/site.sh"
ssh "$PIPELINE_SSH" "srun --gpus 5060ti:1 -A $PIPELINE_ACCOUNT -t 90 bash -s -- $PIPELINE_ROOT" <<'EOF' 2>&1 \
  | grep -v -e "^srun: GPU count" -e "^srun: CPU count" -e "^srun: Memory"
set -euo pipefail
root=$1
OPENBLAS=0.3.30 FFTW=3.3.10
mkdir -p "$root/src" "$root/opt"
cd "$root/src"
echo "building on $(hostname), $(nproc) cores, $(date)"
if [ ! -f "$root/opt/openblas/lib/pkgconfig/openblas.pc" ]; then
  [ -d OpenBLAS-$OPENBLAS ] || { wget -q https://github.com/OpenMathLib/OpenBLAS/releases/download/v$OPENBLAS/OpenBLAS-$OPENBLAS.tar.gz \
    && tar xzf OpenBLAS-$OPENBLAS.tar.gz; }
  (cd OpenBLAS-$OPENBLAS && make -s -j"$(nproc)" NUM_THREADS=64 USE_OPENMP=0 >build.log 2>&1 \
    && make -s PREFIX="$root/opt/openblas" install >install.log 2>&1) || { tail -30 OpenBLAS-$OPENBLAS/build.log; exit 1; }
fi
if [ ! -f "$root/opt/fftw/lib/pkgconfig/fftw3f.pc" ]; then
  [ -d fftw-$FFTW ] || { wget -q https://www.fftw.org/fftw-$FFTW.tar.gz && tar xzf fftw-$FFTW.tar.gz; }
  cd fftw-$FFTW
  for prec in "" "--enable-float"; do
    make -s distclean >/dev/null 2>&1 || true
    { ./configure -q --prefix="$root/opt/fftw" --enable-shared --enable-openmp --enable-threads --enable-avx2 $prec \
      && make -s -j"$(nproc)" && make -s install; } >build.log 2>&1 || { tail -30 build.log; exit 1; }
  done
  cd ..
fi
for lib in "$root"/opt/*/lib; do export PKG_CONFIG_PATH=$lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}; done
echo "LIBS OK openblas $(pkg-config --modversion openblas) fftw3 $(pkg-config --modversion fftw3) fftw3f $(pkg-config --modversion fftw3f)"
EOF
