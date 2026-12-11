# Correct code cannot pass validation at preset L for five kernels in the API campaign

Status: open

The API campaign validates every attempt at S and at L (L is where it times). Ten kernels never validated in
`ds-low-full`. On 2026-12-11 each one's NumPy reference, a correct implementation by definition, was run through the
harness at L at the campaign's precision (`run-framework -f numpy -b <kernel> -p L -d fp32-if-allowed -r 1`, locally,
`HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1`, 6 GB memory cap), and compared with DeepSeek's failures. Where the NumPy
reference fails, no implementation can pass reliably: a different summation order might pass by luck, not by being
more correct.

| Kernel | Precision | NumPy reference at L | DeepSeek's failures (`ds-low-full`, `ds-low-v3b`) | Class |
|---|---|---|---|---|
| kmeans | float32 | fails: `centroids` 2433 of 5400, max rel 6.4e-02, LAPACK ratio 5.3e+03 | at L: 1782 to 2501 of 5400, same size of error | unreachable at L |
| adi | float32 | fails: `u` 35906900 of 36517849, max rel 1.96e-01, ratio 133 | at L: about 36.0M of 36.5M, max rel 0.19 to 0.22, ratio 127 to 156 | unreachable at L |
| fv3_xppm | float32 | fails: `xflux` 79 of 39334350, max rel 5.275e-02, ratio 37.0 | at L: attempts 6, 7, 10 give exactly 79, 5.275e-02, 37.0 | unreachable at L |
| fv3_dycore | float32 | fails: `q_x_flux` 14 of 3995136, max rel 4.3e-03, ratio 4.384 | attempt 10 at L: 14 of 3995136, ratio 4.384; earlier attempts fail at S | unreachable at L |
| fft_3d | float32 | not run (see below) | passes S, times out at L every attempt | check cannot run at L |
| nbody | float32 | two correct float32 orders agree within the default tolerance (below) | at L: about 614 of 58095 `pos`, max rel 1.8 | model failure (bug at L) |
| cloudsc | float64 | passes | at S: 8 of 7680 `tendency_loc_t`, max rel 9.3e-06, the same in 7 attempts | model failure |
| cp2k_grid_integrate | float64 | passes | at S: 15 to 17 of 200 `hab`, or errors | model failure |
| icon_aes_graupel | float64 | not known: over 6 GB | at S: 1030 to 2779 of 11520 `t` | model failure (fails at S) |
| cloudsc_monolith | float64 | not known: over 6 GB | at S: 1272 to 18713 of 23040 `tendency_loc_t` | model failure (fails at S) |

- **The four float32 tolerances were measured at S.** At L, longer chains and more points carry float32 rounding
  past them: kmeans reassigns borderline points that cascade over 20 iterations (its manifest's band, rtol 1.1e-2,
  was measured at S with 8 clusters and dim 4); adi accumulates over its sweeps until nearly every element of `u` is
  out of band. For fv3_xppm and fv3_dycore only a few elements of millions miss, but the harness allows no misses
  (`mismatch_fraction` 0), and DeepSeek's kernels reproduce the NumPy reference's misses exactly.
- **fft_3d: the L reference never finishes.** The manifest says the compiled references lower `np.fft.fftn`/`ifftn`
  to a naive O(N^2) DFT, "correctness-only", and keeps S tiny for that reason. L is 337 x 168 x 168 (9.5 million
  points), 20 iterations. In `ds-low-v3b` every attempt passes S and times out at L (`step TIMEOUT after 540s`); in
  `ds-low-full` it mostly crashed instead, because the NUMA refusal (`job-baseline-uneven-numa-split.md`) stopped the
  reference at once.
- **nbody is reachable.** The manifest calls nbody chaotic and validates the per-step lowering at S, but at L
  (N 19365, 11 steps) blocked float32 runs in two column orders differ by at most 1.8e-2 relative in `pos`, float32
  against float64 by 4.5e-2, and `compare_arrays` at the default tolerances passes both. DeepSeek's hypothesis
  (`ds-low-v3b` attempt 5) blamed "chaotic amplification of float32 summation noise": the small LAPACK ratio (0.37)
  made it stop looking for a bug that shows only at L.
- **The model failures fail at S**, except nbody: icon_aes_graupel, cloudsc_monolith, cloudsc and cp2k_grid_integrate
  never got past the small preset, so their L references do not matter. cloudsc repeats the same 8 misses (relative
  error 9.3e-06 in float64) through seven attempts: a stuck small bug.

**What we do:** in `ds-low-v3b`, adi, fv3_xppm and fv3_dycore were set to status `skipped` in the database on
2026-12-11 before any attempt (the runner claims only `pending` kernels, so they stay untouched; `run` then ends with
exit 3, as not every kernel is `done`). kmeans and fft_3d had already run most of their attempts and finish. Report
the unreachable kernels with this reason, not as model failures.

**Open:**
- Whether to leave the five out of later campaigns, validate them at S only (as fft_3d's and nbody's manifests
  intend), or ask the harness maintainers for float32 bands measured at L.
- icon_aes_graupel and cloudsc_monolith at L need more memory than a laptop: run them on a cluster CPU node if their
  L references ever matter.
- What nbody's bug at L is (S, N=25, passes).
