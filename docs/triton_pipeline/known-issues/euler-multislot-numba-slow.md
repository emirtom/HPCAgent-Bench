# Multi-slot mode makes some Numba kernels very slow on a shared Euler node

Status: workaround (whole NUMA domains only)

- **What happens:** `judge.cpu_slots_per_node` defaults to one slot per NUMA domain the job's cores touch. In that
  mode, `run-framework -f numba` timed conv_2d at S at ~23.5–23.9 ms, but at 0.53 ms with a single slot. reduce_2d
  was ~0.22 ms either way, so only some kernels are affected.
- **Evidence:** diagnostic job 22381535 on Euler, EPYC 7742, 48 cores over 3 NUMA domains (cores 32–63, 96–111).

  | setting | reduce_2d | conv_2d |
  |---|---|---|
  | 48 threads, default slots (3) | 0.221 ms | 23.919 ms |
  | 48 threads, `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` | 0.222 ms | 0.528 ms |
  | 16 threads, default slots (3) | 0.389 ms | 23.520 ms |

  Plain Numba outside the harness (job 22381040) is fast at 48 threads: a 64K-float `prange` sum took 0.027 ms.
- **Ruled out:** plain thread oversubscription. 16 threads under default slots are just as slow.
- **Not identified:** the exact mechanism. Candidates in multi-slot mode: the timed child's core narrowing, its NUMA
  memory binding (`native_call.bind_memory`), or a thread-team size (`languages.grading_ncores` = cores / slots) that
  doesn't match the 48-thread OpenMP/Numba team. Pinning it down needs a few more Euler jobs, each switching one of
  these off.
- **What we do:** `euler_cpu_baseline.sbatch` sets `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` (commit `5a21365bd`).
- **NOT FIXED in the real job:** the S test with that setting (job 22384095, 48 cores = 39 on socket 0 + 9 on
  socket 1, `cpu_slots_per_node=1` confirmed in binding.txt) validated all 8 but stayed slow. conv_2d took 34.7 ms
  (0.53 ms in the diagnostic); the others took 7.5–53 ms, and only reduce_2d (0.24 ms) was fine. Untested
  differences between the diagnostic and the job: the job passes `-e --canon-db <db> --canon-run cpu-numba`
  (recording mode, maybe another code path), and runs 8 kernels in sequence (conv_2d 6th, not 2nd).
- **Diagnostic job 23844205 (2026-12-06, 1.0.5 from PyPI, slots=1, seal on, eu-g5-028-3, 48 cores):** the slowdown
  is neither recording mode nor kernel order. The same kernel is fast in one run and slow in the next, in every mode
  (S, float32, median of 20):

  | kernel | plain, first | recording, first | plain, after others | recording, after others |
  |---|---|---|---|---|
  | conv_2d | 23.381 ms | 0.563 ms | 23.481 ms | 0.651 ms |
  | reduce_2d | | | 16.927 ms | 10.762 ms |
  | ls3df_fragment_patch_density | | | 0.041 ms | 13.476 ms |
  | laplacian_stencil_3d | | | 25.159 ms | 0.338 ms |
  | jacobi_2d | | | 7.647 ms | 7.450 ms |
  | heat_3d | | | 3.169 ms | 2.863 ms |

  So each run lands in a fast or a slow state, by a factor of up to 300, for reasons not yet known. Candidates: the
  48 cores' placement (this job's core ids spanned 0 to 90; the diagnostic script did not record their sockets), the
  Numba threading layer or thread wake-up, and other jobs on the shared node.
- **Second diagnostic (2026-12-07, eu-a2p-183, AMD EPYC 7H12, cores 64-111 = NUMA nodes 4-6 whole, all on socket 1):**
  conv_2d at S, six processes per setting, all stable: default 0.537-0.581 ms, recording mode 0.551-0.588 ms,
  `NUMBA_THREADING_LAYER=omp` 0.546-0.582 ms, `workqueue` 1.59-2.21 ms (slower but stable), `tbb` not installed.
  Plain Numba outside the harness: 0.20-0.37 ms. So neither mode, order nor threading layer causes the swings; the
  one difference from job 23844205 is the placement: there the 48 cores were scattered (ids 0-90) over a shared
  node, here they filled three whole NUMA domains. Likely cause: at S the data sits in the caches, so neighbours on
  the same L3 and memory controllers decide the time.
- **What we do now:** `euler_cpu_baseline.sbatch` times only when the job's cores fill whole NUMA domains, and
  otherwise exits so the chain's next job retries (`ALLOW_PARTIAL_NUMA=1` overrides).
- **Next step:** repeat one kernel several times in one job while recording the sockets, the Numba threading layer
  and the node's other load, to find what decides between the fast and the slow state. Don't trust L times until S
  times are stable.
