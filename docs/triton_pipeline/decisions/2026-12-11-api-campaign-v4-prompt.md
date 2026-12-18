# Campaign prompt v4 names repeated failures and adds three Triton errors to the knowledge base

Date: 2026-12-11

Runs as `ds-low-v4` (version v4, prompt hash `3d06b7401e3b`), with `ds-low-v3b`'s settings, on its 24 kernels minus
the five that correct code cannot pass at L (kmeans, fft_3d, adi, fv3_xppm, fv3_dycore; `known-issues/campaign-l-
validation-unreachable.md`): 19 kernels, extended the same day to all of `ds-low-full`'s kernels except those five
(145; the 126 added are queued after the first 19, in `ds-low-full`'s order), because the comparison that matters is
with `ds-low-full` as a whole: our hand-guided files came from the older pipeline and are no longer compared.
Extended again on 2026-12-18, after its 145 finished (141 validated at least once), to the 29 scientific kernels no
campaign had: 13 with sparse inputs (probe.py passes them now), 12 whose reference needs BLAS, LAPACK or FFTW (built
on scratch, `known-issues/no-openblas-student-cluster.md`) and 4 the pool never listed
(`known-issues/kernels-named-unlike-folder.md`); queued after the 145, one dwarf in turn, with the same settings and
prompt hash. Why: every passable kernel (174 of 179) should have a result from one setting. They have no
`ds-low-full` counterpart, so the v1-vs-v4 comparison stays on the 145. `ds-
low-v3b` is abandoned in its favour: its run was stopped with 3 kernels done (kmeans, nbody, fft_3d), 3 skipped and
18 marked `abandoned` in the database, so nobody continues it; its rows stay. Side A uses v4's attempt-1 prompt.
Who: Emre. Changes against v3b:

- **Repeated failures are named.** The latest attempt's analysis says "It failed exactly as attempts 4 and 6 did
  (...): the changes since then did not remove this failure." when its failure matches an earlier attempt's: the same
  preset and mismatch (output, count, max rel error), the same NaN-position mismatch, the same final exception
  (without its source position; a CompilationError's inner exception), or a timeout at the same preset. Failures with
  no readable cause never match. It also says when the latest code is identical to an earlier attempt's other than
  the best (the diff covers the best). The history table gets a "what failed" column with the same short line.
  Facts only, like the rest of the analysis: it names the repeat, not a remedy.
- **Knowledge base:** `tl.dot` needs K >= 8 on float32 blocks; `tl.static_range` bounds must be constexpr; a name
  assigned in only one branch of an `if` does not exist after it (each reproduced with `triton.compile` for sm_120 on
  Triton 3.8.0); and in part 2, that a small LAPACK test ratio does not clear a kernel when a small set of elements is
  far off.

Why: replayed on the stored failures, the repeat note fires on 64 of `ds-low-full`'s 547 failed iterations and 10 of
`ds-low-v3b`'s first 50; cloudsc failed with the same 8 elements through 7 attempts in `ds-low-full` without the
model remarking on it. nbody in `ds-low-v3b` passed S and failed L with LAPACK ratio 0.37 and max rel error 1.8, and
the model attributed it to float32 chaos, though two correct float32 summation orders agree within the default
tolerance there (`known-issues/campaign-l-validation-unreachable.md`). The three errors are the recurring ones in
`ds-low-v3b` that the v3 knowledge base does not cover.

Comparison: `ds-low-v4` against `ds-low-full` on the same 145 kernels measures all of v3, v3b and v4's prompt changes
together; v3b's three finished kernels are not a comparison (two of them are unreachable at L). The knowledge base
is in the system message, so attempt 1 changes too: Side A (best of 10) must use the attempt-1 prompt of whichever
sequential campaign it is compared with. Measurement changes (per-attempt timed runs, 20 runs at L) are not part of
v4.
