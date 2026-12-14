# Side A of the main experiment is a campaign with `--independent`: 10 attempts per kernel, none sees another

Date: 2026-12-14

`api_campaign.py run --independent` gives every attempt the campaign's attempt-1 prompt and no earlier attempt's code,
error or measurement. A kernel's result is then the best of `--iterations` independent samples. Everything else is the
sequential campaign's: model settings, the one free retry after a static failure or a reply without code, validation
at S and L, profiling, the report measurement of the best kernel, and the database rows. Side A is a new campaign
compared with `ds-low-v4` on the same kernels. Who: emirtom prepared it; the supervisor asked for 10 agents that do
not know of each other, their best result, and a comparison with the pipeline's 10 iterations on 3 to 5 kernels. Why a
flag and not ten campaigns of one iteration: the seed depends on the kernel and the iteration number, so ten such
campaigns would all ask for the same seed, and their results would have to be collected by hand.

Checked before any run: with these tools the prompt hash is `3d06b7401e3b`, and for all 145 `ds-low-v4` kernels the
attempt-1 messages hash to the values the database stored for `ds-low-v4`'s attempt 1. The prompt does not tell the
model that feedback or later attempts follow. The profiler still runs in side A (its output is recorded, not shown), so
both sides are measured alike.

Rules for this campaign:

- **Settings are `ds-low-v4`'s**, the base commit included: `run` would otherwise take `origin/main`. The version tag is
  `v4-parallel`, so `WHERE version = 'v4'` stays the sequential campaign.
- **Run it only from tools that have the flag.** The prompt is unchanged, so older tools pass the prompt check, ignore
  the setting and would run the attempts in sequence with feedback.
- **Kernels:** five dwarfs, with all three bounds and both ends of the roofline. The values are `ds-low-v4`'s best
  kernel at L:

  | Kernel | Dwarf | Bound | % of roof | Attempt 1 -> best (ms) |
  |---|---|---|---|---|
  | `gramschmidt` (case study) | dense linear algebra | DRAM | 13 | 416.77 -> 15.86 |
  | `bout_elm_pb` (case study) | structured grids | L2 | 22 | 12.27 -> 9.47 |
  | `examinimd` | n-body methods | compute | 50 | 14.76 -> 8.23 |
  | `fft_1d` | spectral methods | DRAM | 87 | 16.07 -> 9.53 |
  | `nfa_frontier` (provisional) | finite state machine | L2 | 7 | 225.52 -> 16.27 |

  The team plan gives Leyla the finite state machine dwarf without naming a kernel. `nfa_frontier` stands in until
  Leyla confirms: it is the furthest from the roofline and the only one of the seven not bound by DRAM. Change it
  before the first `run --db`, which fixes the list.

  All are reported. They were chosen with v4's results known, and `examinimd`, `fft_1d` and
  `nfa_frontier` from kernels that v4 improved by more than 1.5x after attempt 1, which favours side B: say so with
  the result. The position on the roofline is the
  sequential result's; side A's best may land elsewhere. `hotspot` was dropped as a second structured grid, `durbin`
  because its v4 kernel ran out of time at L in the recheck on other inputs.
- **Reading the result:** one run per side and kernel, and the same prompt repeated on 18 kernels typically moved the
  best time by 7 %, so smaller differences are ties. The 2026-12-03 decision asks for at least 3 runs of side B; with
  one, the comparison is descriptive. Report side A's pass rate, median, best and spread. Attempt order means nothing in
  side A: for best-of-k against attempt k, average over orders.
- **Both winners go through `recheck_inputs.py`** before a claim: 6 of 141 v4 kernels passed the campaign and were wrong.

Start it (the kernels.txt lines are `<dwarf> <kernel>`):

```bash
T=helpers/scripts/triton_pipeline
D=~/triton-results/api-campaign/ds-low-v4-parallel   # $PIPELINE_RESULTS/api-campaign/<campaign>
mkdir -p $D && printf '%s\n' 'finite_state_machine nfa_frontier' 'dense_linear_algebra gramschmidt' \
    'structured_grids bout_elm_pb' 'n_body_methods examinimd' 'spectral_methods fft_1d' > $D/kernels.txt
caffeinate -i uv run --no-project --python 3.12 $T/api_campaign.py run --db --campaign ds-low-v4-parallel \
    --independent --version v4-parallel --iterations 10 --base 73588b599e7964347505e3623b71eacdd9f289d2 \
    --model CSCS-Inference/deepseek-ai/DeepSeek-V4.1-Flash-1017-batch --temperature 0.7 \
    --max-tokens 128000 --reasoning-effort low --minutes 10 --target L --report L
```

In `ds-low-v4` the first four kernels took 1.05 GPU hours and 7.2 hours of model calls together. `nfa_frontier`,
`huffman_decode` and `utf8_validate` each took 0.16 to 0.27 GPU hours but 5 to 7 hours of model calls, so one of them
sets the wall time: it goes first in the queue, and the run takes about a working day.
