# Five campaigns on 20 kernels drawn at random show which parts of the pipeline matter

Date: 2026-12-24

Each campaign gives every kernel 10 attempts and changes one thing against `ds-low-ab-full`:

| Campaign | Flag | Earlier code and errors | Times and the best attempt | Roofline and ncu digest | Knowledge base |
|---|---|---|---|---|---|
| `ds-low-ab-full` | none | yes | yes | yes | yes |
| `ds-low-ab-independent` | `--independent` | no | no | no | yes |
| `ds-low-ab-errors` | `--errors-only` | yes | no | no | yes |
| `ds-low-ab-times` | `--no-profile` | yes | yes | no | yes |
| `ds-low-ab-noknowledge` | `--no-knowledge` | yes | yes | yes | no |

Independent, errors, times and full add one kind of feedback at a time. KernelBench (arXiv 2502.10517, Table 1) did a
similar comparison on machine learning kernels.

Who: emirtom; the supervisor asked on 2026-12-21 for ablations if time allows. Why: the 8 kernels of `ds-low-v4-parallel`
were partly chosen because the pipeline did well on them. Why a new full campaign although `ds-low-v4` has these kernels:
all five then run over the same days with the same tools, and the two full runs show how much a repeat changes.

## What stays equal

- The settings and the base commit are `ds-low-v4`'s. The full prompt is too: hash `3d06b7401e3b`, and for all 20 kernels the
  messages of attempt 1 and of a made-up attempt 4 are the same with the old tools (4f4e662ec) and the new ones.
- `--no-profile` and `--no-knowledge` only leave text out. The profiler still runs and its output is recorded. Attempt 1
  has the same prompt in every campaign except `ds-low-ab-noknowledge`.
- `--errors-only` has its own analysis text. Calling a kernel "the best" would tell the model which attempt was fastest, so it
  shows the latest validated attempt instead. It also drops the median that the harness prints into the log of a failed
  attempt. Rebuilt from `ds-low-v4`'s attempts on the 20 kernels, none of 200 such prompts holds a measured time. A `timeout`
  outcome is still shown, as an error.
- An ablation has its own prompt hash (`121e40f9f803` without the profile, `2fa1120cb9a4` without the knowledge base,
  `a8dae9dfbe7a` with errors only), so tools that do not know the flags refuse the campaign. `--independent` keeps the
  full hash: run it only from tools with that flag.
- The knowledge base is about 13,000 of the system message's 17,800 characters, so that campaign also has a shorter prompt.
- The measuring scripts on the cluster are the ones deployed on 2026-12-18, newer than this branch's (`gpu_run.sh` md5 e9057039,
  `probe.py` md5 7f9020c7: library paths and sparse inputs). Do not run `deploy_tools.sh` until all five campaigns are done.

## Kernels

Drawn with seed 20261224 from the 137 kernels that `ds-low-full` and `ds-low-v4` both finished, less the 8 of
`ds-low-v4-parallel`; the list and its order are in `helpers/scripts/triton_pipeline/ablations.sh`. The order takes the
dwarfs in turn, so campaigns stopped early still share kernels from many dwarfs. `nussinov` and `dfa` stay although their
`ds-low-v4` kernels are wrong on other inputs: leaving kernels out by the pipeline's result would bias the draw.

## Analysis, fixed before any result

- **Time of a kernel:** the report median of its best attempt, measured again in a job of its own. Every winner goes through
  `recheck_inputs.py` first; a wrong winner counts as no result.
- **Main number:** for each of the four ablations, the ratio of its time to `ds-low-ab-full`'s per kernel, over the kernels
  both solved; the geometric mean with a 95 % interval from resampling kernels, and the median ratio beside it. Sign-flip
  test on the log ratios, with Holm's correction for the four comparisons. The steps independent to errors,
  errors to times and times to full are reported the same way, as descriptive.
- **Kernels without a result** are reported as counts per campaign. In the count of wins, ties (within 7 %, what a repeat
  typically moves) and losses, no result loses against a result.
- **Noise:** the same numbers for `ds-low-ab-full` against `ds-low-v4`, and the attempt-1 times of the four campaigns that share
  the first prompt.
- **Second:** pass rate, best time against attempts, tokens and GPU time.
- 20 kernels and one run each show large effects only. An interval that contains 1 is reported as no clear effect, not as no
  effect. All five campaigns and all 20 kernels are reported.

## Cost

In `ds-low-v4` these 20 kernels took 6.7 GPU hours, 29 hours of model calls and 37 hours in all, one kernel at a time. The
five campaigns run side by side with one worker each: about 35 to 40 GPU hours and about two days. Five workers can
meet the limit of 3 submitted jobs; `gpu.sh` then waits and tries again for up to 30 minutes.

`helpers/scripts/triton_pipeline/ablations.sh start` starts them on the cluster, and starting again resumes them.
