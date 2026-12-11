#!/bin/bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Euler, CPU: the second diagnostic for known-issues/euler-multislot-numba-slow.md. Job 23844205 showed that a run
# lands in a fast or a slow state (conv_2d at S: 0.56 or 23 ms) whatever the mode or order. Each run-framework call
# is a fresh process, so the state is decided per process. This job repeats the same call 6 times per setting to
# see which setting makes it stable: the default (plain and recording mode), each Numba threading layer, and plain
# Numba outside the harness.
#   sbatch euler_numba_diag2.sbatch
# Read the medians per "== setting" in sc-numba-diag2-<job>.out: a setting whose 6 medians all agree is stable.
#SBATCH --job-name=sc-numba-diag2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --sockets-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --mem-per-cpu=2G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=sc-numba-diag2-%j.out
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
{
  lscpu | grep -E "Model name|Socket\(s\)|Core\(s\) per socket|NUMA node[0-9]+ CPU"
  for cpu in $(python -c 'import os; print(*sorted(os.sched_getaffinity(0)))'); do
    cat "/sys/devices/system/cpu/cpu$cpu/topology/physical_package_id"
  done | sort | uniq -c | awk '{print "socket " $2 ": " $1 " cpus"}'
  python -c 'import numba; print("numba", numba.__version__)'
  env | grep -E "^(OMP|NUMBA|MKL|OPENBLAS)_" | sort
}
medians() { grep -oE "median: [0-9.]*ms|no median|FAILED" | sed 's/median: //' | tr '\n' ' '; echo; }
run6() {
  for _ in 1 2 3 4 5 6; do
    hpcagent-bench run-framework -f numba -b conv_2d -p S -d fp32-if-allowed -r 20 2>&1 | grep -E "median|FAILED|Error" \
      || echo "no median"
  done | medians
}
echo "== setting: default"
run6
# Recording mode, each call under a fresh run label so -e never skips it.
echo "== setting: default, recording mode"
for i in 1 2 3 4 5 6; do
  hpcagent-bench run-framework -f numba -b conv_2d -p S -d fp32-if-allowed -r 20 -e \
    --canon-db "$HPCAGENT_BENCH_RESULTS_DIR/canon.db" --canon-run "rec$i" 2>&1 | grep -E "median|FAILED|Error" \
    || echo "no median"
done | medians
for layer in omp workqueue tbb; do
  echo "== setting: NUMBA_THREADING_LAYER=$layer"
  NUMBA_THREADING_LAYER=$layer run6
done
echo "== setting: plain Numba outside the harness (a 48-thread prange stencil on 4096x4096 float32), 6 processes"
for _ in 1 2 3 4 5 6; do
  python - <<'PY'
import time, numpy as np, numba as nb
@nb.njit(parallel=True, cache=False)
def blur(a, out):
    n, m = a.shape
    for i in nb.prange(1, n - 1):
        for j in range(1, m - 1):
            out[i, j] = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])
a = np.random.rand(4096, 4096).astype(np.float32); out = np.empty_like(a)
blur(a, out)
t = []
for _ in range(20):
    s = time.perf_counter(); blur(a, out); t.append(time.perf_counter() - s)
print(f"{sorted(t)[10] * 1e3:.3f}ms layer={nb.threading_layer()} threads={nb.get_num_threads()}")
PY
done
