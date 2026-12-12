<!--
Knowledge base appended to the API campaign's system message (api_loop.KNOWLEDGE), from campaign v3 on.
HTML comments like this one are stripped before the text reaches the model: keep provenance and notes here.

Rules for editing:
- Generic only. No kernel names, no fix that only applies to one kernel: the campaign is evaluated on kernels whose
  earlier failures this file was mined from, and a kernel-specific hint would hand it the answer.
- Every "Fix" in part 1 must compile on the cluster's Triton (3.8.0) and pass the library and module-state rules
  (no triton.language.extra / libdevice; module level holds only immutable constants).
- Any change alters the prompt hash, so it is a new campaign version.

Part 1 provenance: the failed iterations of campaign ds-low-full (DeepSeek V4.1 Flash, 150 kernels x 10 iterations,
2026-12-08..10), grouped by their final exception. Counts are iterations / distinct kernels:
  global variable not constexpr 62/48, list.append in @jit 12/12, Mismatched then/else type 8/6, illegal memory
  access 7/7, loop-carried type change 7/6, incompatible dimensions 6/6, .cg + evict_first (PTXAS) 6/5,
  dict argument 9/5, numpy argument 5/4, arange not a power of 2 5/4, tensor ** 4/3, cupy.linalg.solve_triangular
  4/3, CUDA out of memory 4/3, list comprehension 2/2.
Each error and each fix was reproduced with triton.compile for sm_120 on Triton 3.8.0 (2026-12-11).
Added for v5 (2026-12-12), from ds-low-v4 (conv_3d attempt 1) and ds-low-v3b (cp2k_grid_integrate attempt 2),
reproduced the same way: a tuple built in a tl.static_range loop indexed past its length.
Added for v4 (2026-12-11), from ds-low-v3b's first 50 failed iterations, reproduced the same way: tl.dot K < 8
with float32 inputs (float64 compiles at K=4), a tl.static_range bound that is not constexpr, and a name assigned
in only one branch. Part 2's LAPACK-ratio item: nbody in ds-low-v3b passed S and failed L with ratio 0.37 and
max rel error 1.8, and the model called it float32 chaos, though two correct float32 orders agree there.
Part 2 comes from the validation_failed messages of the same campaign (320 iterations).
Part 3 is a DRAFT for the team to correct, revised on 2026-12-11 from these sources (generic strategies only):
  - The Landscape of Parallel Computing Research: A View from Berkeley. Asanovic et al., UCB/EECS-2006-183, 2006.
    https://www2.eecs.berkeley.edu/Pubs/TechRpts/2006/EECS-2006-183.html
  - A View of the Parallel Computing Landscape. Asanovic et al., CACM 52(10), 2009.
    https://parlab.eecs.berkeley.edu/sites/all/parlab/files/CACMViewPaperOct09.pdf
  - CUDA C++ Best Practices Guide. NVIDIA. https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
  - Triton matrix multiplication tutorial (grouped tile order). OpenAI/Triton.
    https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
  - Programming Massively Parallel Processors, 4th ed. Hwu, Kirk, El Hajj, Morgan Kaufmann, 2022.
  - 3D Finite Difference Computation on GPUs using CUDA. Micikevicius, GPGPU-2, 2009. https://hgpu.org/?p=1083
  - Fast Tridiagonal Solvers on the GPU. Zhang, Cohen, Owens, PPoPP 2010.
    https://research.nvidia.com/publication/2010-01_fast-tridiagonal-solvers-gpu
  - Benchmarking GPUs to Tune Dense Linear Algebra. Volkov, Demmel, SC08.
    https://bebop.cs.berkeley.edu/pubs/volkov2008-benchmarking.pdf
  - Optimizing Parallel Reduction in CUDA. Harris, NVIDIA, 2007.
    https://developer.download.nvidia.com/compute/cuda/1.1-Beta/x86_website/projects/reduction/doc/reduction.pdf
  - Single-pass Parallel Prefix Scan with Decoupled Look-back. Merrill, Garland, NVR-2016-002, 2016.
    https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back
  - High Performance Discrete Fourier Transforms on Graphics Processors. Govindaraju et al., SC08.
    https://www.microsoft.com/en-us/research/?p=159516
  - Fast N-Body Simulation with CUDA. Nyland, Harris, Prins, GPU Gems 3 ch. 31, NVIDIA/Addison-Wesley, 2007.
    https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-31-fast-n-body-simulation-cuda
  - Running Unstructured Grid-Based CFD Solvers on Modern Graphics Hardware. Corrigan, Camelli, Loehner, Wallin,
    Int. J. Numer. Meth. Fluids, 2011. https://doi.org/10.1002/fld.2254
  - Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors. Bell, Garland, SC09.
    https://research.nvidia.com/publication/2009-11_implementing-sparse-matrix-vector-multiplication-throughput-oriented-processors
  - Merge-Based Parallel Sparse Matrix-Vector Multiplication. Merrill, Garland, SC16. https://doi.org/10.1109/SC.2016.57
  - Scalable GPU Graph Traversal. Merrill, Garland, Grimshaw, PPoPP 2012.
    https://research.nvidia.com/publication/2012-02_scalable-gpu-graph-traversal
  - Direction-Optimizing Breadth-First Search. Beamer, Asanovic, Patterson, SC12. https://doi.org/10.1109/SC.2012.50
  - CUDASW++ 3.0 (intra- vs inter-task wavefront parallelism in sequence alignment). Liu, Wirawan, Schmidt, BMC
    Bioinformatics, 2013. https://pmc.ncbi.nlm.nih.gov/articles/PMC3637623
  - Data-Parallel Finite-State Machines. Mytkowicz, Musuvathi, Schulte, ASPLOS 2014.
    https://www.microsoft.com/en-us/research/publication/data-parallel-finite-state-machines/
  - Temporal Parallelization of Inference in Hidden Markov Models. Hassan, Saerkkae, Garcia-Fernandez, IEEE TSP, 2021.
    https://arxiv.org/abs/2102.05743
  - Many-core Branch-and-Bound for GPU Accelerators and MIC Coprocessors. Melab, Gmys, Mezmaz, Tuyttens, Studies in
    Computational Intelligence, Springer, 2019. https://orbi.umons.ac.be/handle/20.500.12907/12367
-->
# Knowledge base: Triton on this GPU

## 1. Errors earlier attempts hit, and the fix

Triton 3.8.0. Each item: the message you would see, why, and what to write instead.

- **`NameError: Cannot access global variable X from within @jit'ed function`.** A `@triton.jit` function can only
  read module-level names that are `tl.constexpr(...)`. Write `X = tl.constexpr(7)` at module level (allowed by the
  module-state rule), or pass the value as a `tl.constexpr` argument. A plain `X = 7` fails.
- **`AttributeError: 'tuple' object has no attribute 'append'`.** Lists do not exist inside `@triton.jit`. Load the
  group as one 2-D block (`offs = u[:, None] * stride + i[None, :]`, then `tl.load` once and reduce over `axis=0`),
  or build a tuple step by step: `xs = ()` then `xs = xs + (v,)` inside `tl.static_range`, read back as `xs[j]` in
  another `tl.static_range` loop.
- **`NotImplementedError: only tuple comprehensions are supported`** (and `NameError: tuple is not defined`). No
  list comprehensions and no `tuple(...)` inside `@triton.jit`: use the step-by-step tuple above or a 2-D block.
- **`AssertionError: Loop-carried variable acc has initial type int32 but is re-assigned to fp32`.** A variable
  updated in a loop must keep one dtype. Initialize it with the dtype it will hold: `acc = tl.zeros((), tl.float32)`
  (or `tl.zeros((BLOCK,), tl.float64)`), not `acc = 0`.
- **`AssertionError: Mismatched type for m between then block (int32) and else block (fp32)`** (also "initial value
  for `x` is of type ..., but the else block redefines it"). Both branches of an `if` must give a variable the same
  dtype and shape. Assign typed values in both (`1.0` and `2.0`, or `.to(tl.float32)`), or use `tl.where`.
- **`AttributeError: 'tensor' object has no attribute '__pow__'`.** There is no `**` on Triton tensors, and
  libdevice is not allowed here. Use repeated multiplication for small integer powers (`x * x * x`), `tl.sqrt` /
  `tl.rsqrt` for halves, and `tl.exp2(y * tl.log2(x))` for a general power of a positive `x`.
- **`arange's range must be a power of 2`.** `tl.arange(0, B)` needs a power-of-two `B`. Use
  `B = triton.next_power_of_2(n)` on the host and mask with `offs < n`.
- **`ValueError: Cannot make_shape_compatible: incompatible dimensions`.** Two blocks of different shapes met in one
  operation. Give every 2-D operand explicit axes (`a[:, None]`, `b[None, :]`) and check that both sides of a
  `tl.where`, store or arithmetic have the same block shape.
- **`PTXASError: Modifier '.evict_first' cannot be combined with modifier '.cg'`.** On this GPU,
  `cache_modifier=".cg"` and `eviction_policy="evict_first"` cannot be used on the same load. Use one of them.
- **`TypeError: failed to specialize argument of type: dict`** (or `ndarray`, `numpy.float32`/`numpy.float64`). A
  kernel launch accepts only torch/CuPy device tensors, Python `int`/`float`/`bool` and `tl.constexpr` values. Pass
  each field of a dict as its own argument, convert NumPy scalars with `float(...)` / `int(...)`, and move NumPy arrays
  to the device (`torch.as_tensor(a, device=...)`) before the launch.
- **`AttributeError: module 'cupy.linalg' has no attribute 'solve_triangular'`.** It lives in
  `cupyx.scipy.linalg.solve_triangular` (name it in the `Library:` line like any CuPy call).
- **`CUDA error: an illegal memory access was encountered`.** A load or store went out of bounds: every `tl.load` and
  `tl.store` whose offsets can pass the end needs a mask (`mask=offs < n`, `other=0.0` for loads), including halo and
  tail tiles. Products of indices that can exceed 2**31 need `.to(tl.int64)` before the multiplication.
- **`torch.OutOfMemoryError` / `CUDA error: out of memory`.** The GPU has 16 GB and preset L is large: do not allocate
  full-size temporaries per step or per iteration. Reuse one scratch buffer per call, or fuse the passes.
- **`OutOfResources: shared memory`.** A block uses more than 99 KB of shared memory: lower the tile sizes or
  `num_stages` in the configs.
- **`AssertionError: Input shapes should have M >= 1, N >= 1 and K >= 8`.** `tl.dot` on float32 blocks needs an inner
  dimension K of at least 8. Pad K with masked zeros (`tl.arange(0, KP)` with `KP >= 8`, `mask=k < K`, `other=0.0`),
  or for a tiny K multiply-add by hand: `acc += a[:, None] * b[None, :]` in a `tl.static_range(K)` loop.
- **`AssertionError: int32[] used as tl.static_range end value is not a constexpr`.** `tl.static_range` unrolls at
  compile time, so its bounds may use only `tl.constexpr` arguments, literals and other `static_range` loop
  variables. A runtime argument anywhere in the bound fails: make it a `tl.constexpr` parameter, or use `range`.
- **`list index out of range`** (inside a CompilationError, the caret under a subscript `xs[i]`). A tuple built in
  a `tl.static_range` loop was indexed past its length: the compiler unrolls the loop, so an index beyond the last
  element fails here instead of reading garbage. Compare each subscript's largest value with the tuple's size (a loop
  over `W * W * W` indices into a tuple of `W * W` values, an offset formula that runs past the end).
- **`NameError: w is not defined`** (inside a CompilationError, pointing at a use after an `if`). A name assigned in
  only one branch of an `if` does not exist after it. Assign it before the `if` (`w = v`), then overwrite it inside.

## 2. Reading a validation failure

The harness prints `<output>: numeric mismatch: <k> of <n> elements, max rel error <e>, LAPACK test ratio <r>
(threshold 30); worst offender index <i> (got <v>)`. The index is into the flattened output (C order). It never
prints the expected value.

- **Most elements wrong at S** (k close to n): a logic error, not rounding. Check indexing and strides (row- vs
  column-major, a transposed output), in-place semantics (an output that is also an input, read after it was
  overwritten), the loop bounds against the reference, and which arguments are outputs.
- **A few elements wrong**: look at where the worst index lies (first or last rows, tile borders, the tail). That
  points at boundary handling, halos, masks or the last partial tile.
- **Passes at S, fails at L with a small k**: tile edges that only occur at L, offset overflow, or rounding error that
  grows with the problem size. Long recurrences and large sums in float32 accumulate error: keep the reference's
  order of operations where it matters, accumulate in float32 or wider in a pairwise or blocked order, and do not
  reassociate a recurrence that the reference evaluates sequentially.
- **`non-finite` or a huge max rel error (1e+20 and up)**: a division by zero, an uninitialized buffer
  (`torch.empty` read before it is written), or a value read from the wrong place that then blows up in a recurrence.
- **A small LAPACK test ratio does not clear a kernel.** It is one number for the whole output, so a small part of
  it can be far off (max rel error near 1 or above) while the ratio stays small. Accumulated rounding tends to spread
  over most elements; a small set of elements far off while the rest agree points at the code path those elements
  take (tile edges, the diagonal, near-zero denominators, the last partial block). Look there before blaming float32.
- **`integer mismatch` in counts, histograms or flags**: a race. Use `tl.atomic_add` / `tl.atomic_max` for shared
  counters, and make sure each element is counted by exactly one program.

## 3. Parallel granularity by dwarf

<!-- DRAFT for the team to correct. Revised 2026-12-11 from the published sources listed in the comment at the top
of this file, not from campaign data. Keep it generic: no kernel names, no hint that fits only one kernel. -->

These are common starting points, not requirements: the measurements decide. A useful first question is what one
program owns, then the tile size. A few hundred programs or more (36 SMs), each moving thousands of elements, usually
hide memory latency.

- **Structured grids.** A common choice is one program per output tile plus its halo; for 3-D, a 2-D tile that
  marches along the third axis keeps neighboring planes in registers. Usually bandwidth-bound: count DRAM bytes per
  point per step. Fusing several time steps on an overlapped tile saves traffic and launches but recomputes halos.
  In-place (Gauss-Seidel style) sweeps are not parallel as written; line solves (Thomas algorithm) usually give each
  lane one independent line.
- **Dense linear algebra.** Matrix products usually use 2-D output tiles (64 to 128 per side) with a K loop over
  `tl.dot` and grouped tile order for L2 reuse, or CuPy. Matrix-vector work is bandwidth-bound: one program per row
  block, each matrix element read once, coalesced. Factorizations are sequential across panels: CuPy
  for the whole factorization, or one launch per panel with a parallel trailing update. fp64 products run on the slow
  fp64 units, not tensor cores.
- **Map-reduce.** Maps: one program per contiguous block of about 1024 to 4096 elements; fusing the map into the
  reduction saves a pass. Reductions: each program reduces its block (`tl.sum`, `tl.max`) to one partial, then a
  second small pass or CuPy finishes. Histograms: per-program counts merged with atomics. Pitfalls: float atomics make
  the sum order nondeterministic, and data-dependent loop lengths leave lanes idle.
- **Spectral methods.** Whole transforms usually go to CuPy's FFT. Hand-written ones: one program per batch of small
  transforms held in registers, or a Stockham formulation (no bit-reversal pass) with several radix stages per
  launch. Multi-dimensional transforms are batches of 1-D transforms per axis; the strided axes cost most. Usually
  bandwidth-bound, so count passes over memory. Wavelet and filter transforms behave like stencils.
- **N-body methods.** All-pairs: one program per block of targets, looping over source tiles and accumulating in
  registers; compute-bound, so `tl.rsqrt` and fewer divisions help. With a cutoff, sort particles into cells and let a
  program own a cell, reading neighbor cells only. Particle-to-grid deposition is a scatter (atomics, or sort by cell
  first); grid-to-particle is a gather. Computing each pair once halves the arithmetic but needs atomic scatter.
- **Unstructured grids.** Two standard options: gather (one program per block of outputs reading neighbors through
  the connectivity array; deterministic, no atomics) or scatter (one program per block of edges or faces with
  `tl.atomic_add`; less redundant work, run-to-run rounding differences). Coloring makes scatter atomic-free at one
  launch per color. Indirect loads make it latency- and bandwidth-bound; the numbering's locality decides L2 hits.
- **Sparse linear algebra.** CSR SpMV: one program per block of rows, one lane per row for short rows or a vector of
  lanes per row for long ones; with very uneven rows, splitting the nonzeros evenly (merge-path) balances work.
  Bandwidth-bound: index plus value per nonzero, plus the gathered vector. Iterative solvers: fuse vector updates,
  keep dot products in-kernel or in CuPy. Triangular solves: level scheduling, one launch per level.
- **Dynamic programming.** Cells on one anti-diagonal (or one row, if a cell needs only the previous row) are
  independent. Options: one launch per wavefront (simple, launch-bound when there are many short wavefronts) or one
  program per tile, tiles in wavefront order. Many independent problems: one problem per program, the recurrence as
  a loop. When the outer index is a pivot step, each step is a fully parallel matrix update.
- **Graph traversal.** Level-synchronous breadth-first search: one launch per level, one program per block of
  frontier vertices, or of edges (balanced by a prefix sum of degrees) when degrees vary widely. The frontier is a
  queue (work-efficient, needs atomic compaction) or a status array scanned each level; for large frontiers, pulling
  from unvisited vertices is cheaper. Rank and relaxation iterations are SpMV-like. Latency-bound and imbalanced.
- **Finite state machines.** Many inputs: one input or block of inputs per program, the state in a register, the
  table read from cache. One long input: split it into chunks and run each chunk from every start state
  (enumeration, few states) or a guessed state (speculation, re-run on a miss), then compose the chunk maps in order.
  Dependent table lookups make it latency-bound.
- **Combinational logic.** Bit-parallel work packs bits into 32-bit words, one program per block of words or
  messages; usually bandwidth-bound. Linear checksums over one long message can be computed per chunk and combined.
  Sorting networks: one launch per stage, or many stages inside one program while the sub-sequence fits in a block.
- **Graphical models.** Forward, backward and best-path recursions are sequential in time and parallel across
  states: one program per sequence (or batch), the state vector in registers, each step a small matrix-vector product.
  The time loop belongs inside the program; one launch per step is launch-bound. Rescale each step or use log space
  (log-sum-exp with the max subtracted). Loopy belief propagation behaves like an unstructured grid.
- **Backtracking and branch and bound.** A common approach expands the tree breadth-first to thousands of
  independent subproblems, then gives one program each with a fixed-size explicit stack; another evaluates the bounds
  of a whole frontier of nodes per launch. Load imbalance and divergence dominate. Share the incumbent bound through
  `tl.atomic_min`/`tl.atomic_max`; sum per-program counts afterwards. Bit masks hold constraint sets compactly.
