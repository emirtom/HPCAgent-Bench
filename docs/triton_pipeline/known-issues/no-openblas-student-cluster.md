# No OpenBLAS or FFTW on the student cluster: BLAS and FFT kernels can't be validated there

Status: worked around on `emre/improve-pipeline` (2026-12-18): both built on scratch

- **What happens:** neither the login node nor the 5060 Ti compute nodes have OpenBLAS (`pkg-config openblas`
  fails; only the reference `libblas.so` is installed) or FFTW (`pkg-config fftw3 fftw3f` fails, no `fftw3.h`). The
  harness's C reference is generated from the NumPy reference, with dense `@`, `dot` and `linalg` as `cblas_*` and
  LAPACKE calls and FFTs as `fftw_plan_*` (`hpcagent_bench/envs/libraries.yaml`), so it cannot be built: `RuntimeError:
  gemm_fp64.c calls cblas_*, but no BLAS links for c here (libraries.yaml blas: pkg-config openblas and a trial link
  found none)`. Confirmed with `run-framework -f cc -b gemm -p S` on studgpu-node01, 2026-11-25 and again 2026-12-18;
  `qe_cegterg`'s C reference stops on `fatal error: fftw3.h: No such file or directory` (2026-12-18).
- **Scope:** the API campaigns skipped 12 kernels whose NumPy reference matched a BLAS pattern (and 13 with sparse
  inputs, for probe.py). A sparse `A @ x` is lowered to a loop over the stored entries, not to BLAS: `cg` and `spmv`
  build without OpenBLAS's help. Four of the skipped kernels also need FFTW (`qe_cegterg`, `qe_regterg`,
  `qe_vexx_k`, `ls3df_scf`).
- **What we do:** OpenBLAS 0.3.30 (BLAS, CBLAS, LAPACK, LAPACKE; `NUM_THREADS=64 USE_OPENMP=0`, target detected as
  HASWELL, which runs on every 5060 Ti node) is built into `$PIPELINE_ROOT/opt/openblas` and FFTW 3.3.10 (double and
  single precision, OpenMP and threads) into `$PIPELINE_ROOT/opt/fftw`, each in a 3-core GPU job (a GPU job gets
  3 CPUs; `-c 16` is refused). `gpu_run.sh` puts every `$PIPELINE_ROOT/opt/*/lib` on `PKG_CONFIG_PATH` and
  `LD_LIBRARY_PATH`. With them, the C references of `gemm`, `largest_eigenval`, `eigh_generalized` (LAPACK), `cg` and
  `spmv` build and run at S, and so do those of the FFT kernels `qe_cegterg`, `qe_regterg`, `qe_vexx_k` and
  `ls3df_scf` (2026-12-18). The campaign's `select` no longer skips BLAS or sparse kernels.
- **Everyone builds their own:** scratch folders are `drwx------`, so nobody can use another person's build.
  `build_libs.sh` does it in one GPU job, and the campaign's preflight (`check` and `run`) refuses without the
  libraries, so a run never claims a BLAS or FFT kernel it cannot validate.
- **Open:** the final `gpu_triton` run (`examples/sc_triton/gpu_triton.sbatch`) needs the same two paths.
