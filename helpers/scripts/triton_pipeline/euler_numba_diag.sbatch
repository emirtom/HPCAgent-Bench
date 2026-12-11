#!/bin/bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Euler, CPU: one diagnostic job for known-issues/euler-multislot-numba-slow.md, run before the L baseline.
# The diagnostic job timed conv_2d at S at 0.53 ms with one judge slot, but the real baseline job (same setting) at
# 34.7 ms. Untested differences between the two: recording mode (-e --canon-db --canon-run) and conv_2d's place
# in the kernel order. This job varies one at a time, on the same 48 cores, with euler_cpu_baseline.sbatch's
# environment. Same install as euler_cpu_baseline.sbatch.
#   sbatch euler_numba_diag.sbatch
# Read the four "== case" medians in sc-numba-diag-<job>.out: if only the recording or the order case is slow, that
# is the cause; if all four are fast, the baseline job can run; if all are slow, the node or binding is the cause.
#SBATCH --job-name=sc-numba-diag
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --sockets-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=sc-numba-diag-%j.out
set -euo pipefail

ulimit -c 0
module load stack/2024-06 gcc/12.2.0 python/3.12.8
module load openblas/0.3.24
# shellcheck disable=SC1090
source "${VENV:-$HOME/hpcagent-bench}/bin/activate"
# A PyPI install ships no helpers/ for cluster/env.sh to source, and preflight refuses numba (it only admits
# deterministic sweep columns), so this sets what numba grading needs from them: the OpenMP launch environment that
# native_call.check_launch_env requires, and every thread count at this job's cores (flags.cpu_env). (env.sh's hash
# seed is for dace's code generation, which the numba column does not use.)
OMP_THREAD_LIMIT=$(nproc)
export OMP_THREAD_LIMIT
ulimit -s "$(ulimit -H -s)"
eval "$(python -c 'from hpcagent_bench import flags
for k, v in flags.cpu_env(flags.Mode.MULTI_CORE).items(): print(f"export {k}={v}")')"
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1
unshare --user true 2>/dev/null || export HPCAGENT_BENCH_GRADING_SEAL=false
export HPCAGENT_BENCH_RESULTS_DIR=${RESULTS:-$SCRATCH/sc-numba-diag}/$SLURM_JOB_ID
mkdir -p "$HPCAGENT_BENCH_RESULTS_DIR"
echo "host: $(hostname)  bench: $(hpcagent-bench --version)  seal: ${HPCAGENT_BENCH_GRADING_SEAL:-on}"
python -c 'import os; print(len(os.sched_getaffinity(0)), "cores:", sorted(os.sched_getaffinity(0)))'
db=$HPCAGENT_BENCH_RESULTS_DIR/canon.db
plain() { hpcagent-bench run-framework -f numba -b "$1" -p S -d fp32-if-allowed -r 20 || echo "diag: $1 FAILED"; }
record() {
  hpcagent-bench run-framework -f numba -b "$1" -p S -d fp32-if-allowed -r 20 -e --canon-db "$db" --canon-run "$2" \
    || echo "diag: $1 FAILED"
}
echo "== case 1: conv_2d first, plain (the fast diagnostic)"
plain conv_2d
echo "== case 2: conv_2d, recording mode"
record conv_2d first
echo "== case 3: conv_2d after five other kernels, plain"
for k in reduce_2d ls3df_fragment_patch_density laplacian_stencil_3d jacobi_2d heat_3d; do plain "$k"; done
plain conv_2d
echo "== case 4: conv_2d after five other kernels, recording mode (the slow baseline job)"
for k in reduce_2d ls3df_fragment_patch_density laplacian_stencil_3d jacobi_2d heat_3d; do record "$k" later; done
record conv_2d later
hpcagent-bench run-framework --summarize "$db" --canon-run later
