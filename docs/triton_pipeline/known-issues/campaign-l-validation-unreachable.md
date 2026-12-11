# Validation at preset L cannot pass for kmeans (fp32) or finish for fft_3d, whatever the kernel

Status: open

The API campaign validates every attempt at S and at L (L is where it times). Three of the ten kernels that never
validated in `ds-low-full` fail at L in `ds-low-v3b` too, attempt after attempt, while passing at S. Checked
2026-12-11, two of the three cannot pass at L for any implementation; the third can, and the model misread why it
failed.

- **kmeans (float32): unreachable.** The NumPy reference itself, run through the harness at L in float32
  (`run-framework -f numpy -b kmeans -p L -d float32 -r 1`, local, `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1`),
  fails against the compiled reference: `centroids: numeric mismatch: 2433 of 5400 elements, max rel error 6.4e-02,
  LAPACK test ratio 5.3e+03 (threshold 30)`. DeepSeek's L attempts in `ds-low-v3b` were 2434, 2501, 2384 and 1782 of
  5400. The manifest's fp32 band (`conditioning_by_precision: fp32: rtol 1.1e-2`) was measured at S (8 clusters,
  dim 4, a borderline point moving centroids 3.5e-3); at L (50 clusters, dim 108, 31239 points, 20 iterations)
  reassigned points cascade far past it. Our team skipped fp32 kmeans for the same reason before the API campaign.
- **fft_3d: the L reference never finishes.** The manifest says the compiled references (NumpyToX C and numba) lower
  `np.fft.fftn`/`ifftn` to a naive O(N^2) DFT, "correctness-only", and keeps S tiny for that reason. L is
  337 x 168 x 168 (9.5 million points) with 20 iterations, so the reference that L validation needs cannot finish:
  every `ds-low-v3b` attempt passes S and times out at L (`step TIMEOUT after 540s`, 5 of 5 so far). In
  `ds-low-full` the same kernel mostly crashed instead, because the NUMA refusal
  (`job-baseline-uneven-numa-split.md`) stopped the reference at once; with the campaign's fix
  (`HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` in `gpu_run.sh`) the reference now runs, and runs out of time.
- **nbody (float32): reachable; the model's attempts have a real bug at L.** The manifest notes nbody is chaotic and
  validates the per-step lowering at S. But at L (N 19365, 11 leapfrog steps) two correct float32 summation orders
  stay close: blocked float32 runs in two column orders differ by at most 1.8e-2 relative in `pos` (1 of 58095
  elements beyond 1e-2), float32 against float64 by 4.5e-2 (4 elements), and the harness's `compare_arrays` passes
  both (script: a blocked leapfrog with the initializer's inputs, run 2026-12-11). DeepSeek's L attempts fail with
  `pos: numeric mismatch: ~614 of 58095 elements, max rel error 1.8` and LAPACK ratio 0.37. Its hypothesis
  (`ds-low-v3b` attempt 5) blamed "chaotic amplification of float32 summation noise ... which no faithful
  implementation can reproduce": the small backward error made it stop looking for a bug that appears only at L.

**What we do:** nothing yet. `ds-low-v3b` runs all three to the end; kmeans and fft_3d cost GPU time with no
chance of passing (fft_3d about 10 minutes per attempt). Report them with the reason, not as model failures.

**Open:**
- Whether the campaign should validate these kernels at S only (as their manifests intend), or skip them at L.
- Whether the other seven never-validated kernels (adi, fv3_xppm, fv3_dycore, icon_aes_graupel, cloudsc,
  cloudsc_monolith, cp2k_grid_integrate) have the same kind of problem: check by running the NumPy reference at L
  in float32 through `run-framework`, as for kmeans.
- What nbody's bug at L is (S N=25 passes): tile edges at N=19365, the diagonal across tiles, or the energy terms.
- Whether a hint in the feedback that a small LAPACK ratio with many elementwise misses can still be a bug would
  help (a later prompt version; the knowledge base is fixed for `ds-low-v3b`).
