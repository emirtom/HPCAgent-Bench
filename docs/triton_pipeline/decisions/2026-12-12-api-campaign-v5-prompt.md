# Campaign prompt v5 profiles a slower attempt beside the best and orders the digest by GPU time

Date: 2026-12-12

Prepared on branch `emre/prompt-v5` (prompt hash `dd0b6901a426`; v4 is `3d06b7401e3b`), not run yet: it waits
until `ds-low-v4` has finished, and stays off `emre/improve-pipeline` until then, since a `ds-low-v4` runner on v5
tools would be refused. Who: Emre. Changes against v4:

- **A slower attempt is profiled beside the best.** When the latest attempt validated but was slower than the best,
  the analysis adds a table of both attempts at L: harness median, GPU time of all launches, launch count, bound and %
  of roof, DRAM and L2 traffic, compute / L2 / DRAM utilization, and for the heaviest launch its registers, achieved
  occupancy, occupancy limiter and top stall. All of it is already recorded for every passing attempt (roofline
  cells, the ncu summary, the digest); before v5 the model saw only that the attempt was slower. A compact table
  rather than a second full digest: up to about 8,000 more characters on every such attempt, and two long similar
  texts to compare by hand. It applies often: after a first validated attempt, 439 of 813 passing attempts in
  `ds-low-full` and 124 of 220 in `ds-low-v4` (to 2026-12-12 00:30) were slower than the best so far.
- **The digest is ordered by GPU time.** ncu's progress and warning lines are dropped and the kernel sections are
  ordered heaviest first before the cut at 8,000 characters. Before, 73 of 164 passing attempts with a digest
  (the local `ds-low-full` and `ds-low-v4` folders) reached the cut, and for 19 it dropped the section of the kernel
  with the most GPU time; with the new order, 1 (a PyTorch library launch outside the profiled eight). This changes
  the best attempt's digest too, which every prompt from attempt 2 on shows.
- **Knowledge base:** `list index out of range` inside a CompilationError means a tuple built in a
  `tl.static_range` loop was indexed past its length (reproduced with `triton.compile` for sm_120 on Triton 3.8.0;
  hit by conv_3d in `ds-low-v4` and cp2k_grid_integrate in `ds-low-v3b`).

Comparison: a `ds-low-v5` campaign on `ds-low-v4`'s 145 kernels and settings against `ds-low-v4` measures the three
changes together. The knowledge base is in the system message, so attempt 1 changes too: Side A (best of 10) must use
the attempt-1 prompt of whichever sequential campaign it is compared with.
