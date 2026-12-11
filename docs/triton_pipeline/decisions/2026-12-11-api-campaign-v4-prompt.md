# Campaign prompt v4 names repeated failures and adds three Triton errors to the knowledge base

Date: 2026-12-11

Prepared on branch `emre/prompt-v4`, not run yet; it waits until `ds-low-v3b` has finished, since any prompt change
alters the prompt hash (v4: `3d06b7401e3b`, v3b: `0d6115450754`) and a `ds-low-v3b` runner on v4 tools would be
refused. Who: Emre. Changes against v3b:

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

Comparison: a v4 campaign compared with `ds-low-v3b` on the same kernels and settings measures both changes together
(one combined run, as for v3). The knowledge base is in the system message, so attempt 1 changes too: Side A (best
of 10) must use the attempt-1 prompt of whichever sequential campaign it is compared with. Measurement changes
(per-attempt timed runs, 20 runs at L) are not part of v4.
