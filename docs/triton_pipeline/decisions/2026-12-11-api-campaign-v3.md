# Campaign v3 changes the feedback and adds a knowledge base, on 24 kernels, against ds-low-full

Date: 2026-12-11

Campaign version `v3` runs the API campaign with richer feedback and a knowledge base in the system message, on the
24 kernels where the last full run says most: the 10 that never validated in `ds-low-full` (kmeans, nbody, fft_3d,
cp2k_grid_integrate, adi, fv3_xppm, icon_aes_graupel, fv3_dycore, cloudsc, cloudsc_monolith) and the 14 that have our
hand-guided file. Model and settings stay those of `ds-low-full` (DeepSeek V4.1 Flash, low effort, 128k tokens,
temperature 0.7, 10 iterations), its baseline. Changes, all on `emre/improve-pipeline`:

1. From attempt 2 on, the latest attempt (failed or slower) is shown as a diff against the best kernel, in full when
   the diff is longer than the code. Before, a failed attempt was shown by its hypothesis and log only, once any
   attempt had validated.
2. A numeric mismatch also gives the worst offender's coordinates, from the flat index and the output's shape in the
   manifest. The expected value is never shown: the harness withholds it on purpose.
3. A validation failure where no CPU reference answered raises an infrastructure error instead of counting as
   `validation_failed` (27 iterations of `ds-low-full`, and 8 of its report measurements, failed that way).
4. `gpu_run.sh` sets `HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1`: the job's 3 cores sometimes span two NUMA domains
   unevenly, and the harness then refused to grade the CPU reference.
5. `helpers/scripts/triton_pipeline/prompt/knowledge.md` is appended to the system message: the Triton 3.8 errors of
   `ds-low-full` with a checked fix each, how to read a validation failure, and parallel granularity by dwarf (a draft
   for the team to correct). It names no kernel, since v3 is scored on kernels it was mined from.

v3 is one combined run, not one run per change: its result is the combined effect against `ds-low-full`. Side A of
2026-12-03-experiment-best-of-10-vs-pipeline.md (best of 10) comes after v3 and uses v3's attempt-1 prompt (system
message with the knowledge base, task, `FIRST`), so both sides start from the same text. Who: Emre. Why: the 10
kernels fail on recurring Triton errors and on feedback that hid the failed code; the 14 show whether the changes
cost speed where we can compare; a 24-kernel run costs about 8 GPU hours instead of about 51 for all 150.
