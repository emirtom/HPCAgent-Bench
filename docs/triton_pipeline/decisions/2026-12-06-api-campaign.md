# An API campaign runs five one-shot iterations on every kernel the student cluster can run, three at a time

Date: 2026-12-06

`helpers/scripts/triton_pipeline/api_campaign.py` (with `api_loop.py`, built on 2026-12-05-llm-provider-layer.md)
gives one model every kernel the student cluster can run today and collects the results for an analysis across
kernels. It is a study, not a batch: the tools stay on branch `justus/api-automization`, not `main` (2026-12-06),
and the kernels it writes stay in the campaign folder and under `refs/campaign/`, and are not ours until a batch
reviews them. Who: emirtom. Why: one setting over about 100 kernels shows where one-shot generation with profiler
feedback works and where it fails, by dwarf and by bottleneck, before the pipeline is final (Emre's decision of
2026-12-04 to improve the pipeline before automating it, on branch `emre/improve-pipeline`).

- **Five iterations, one cluster run each.** Every call is one-shot; between calls plain code adds all the analysis
  of the earlier runs (medians, roofline row, ncu digest, error logs, the history of hypotheses) to the next prompt.
  The best kernel is reported after five.
- **The next prompt starts from the best kernel so far**, not the last attempt, with every attempt in a history
  table so a failed idea is not proposed again.
- **Cluster runs count.** A missing code block or a static-test refusal gets one free retry; failures of the API,
  ssh or the cluster never count.
- **Scope:** the open kernels without BLAS (no OpenBLAS on the student cluster) or sparse inputs (no probe/ncu
  support), plus the 14 done kernels, regenerated from scratch and compared with our hand-guided versions measured
  at the same base. 105 kernels on 2026-12-06.
- **At most three kernels at a time**, one cluster checkout each: the QOS (`sacctmgr show qos etomrukcu-dphpc`,
  2026-12-06) runs one job per student and takes three submitted (MaxSubmitJobsPU=3, DenyOnLimit refuses a fourth),
  so `--workers` accepts 1 to 3. The other workers make their LLM calls while one job runs.
- **Everything is logged per iteration**: tokens per call (prompt, cached, completion, reasoning), time per phase
  (LLM, commit, sync, static tests, GPU queue, GPU job, roofline), each GPU step's seconds, the S and L medians, the
  ncu summary and the roofline cells, in `result.json`, a readable `log.md` per kernel and `iterations.csv`. Why: the
  experiment decisions of 2026-12-03 report tokens and GPU time next to every result.
- **Pilot model: DeepSeek V4.1-Flash** (`CSCS-Inference/deepseek-ai/DeepSeek-V4.1-Flash-1017-batch`) at
  `--reasoning-effort low --max-tokens 80000`. At a 32,000-token budget it never answered the hotspot prompt, at any
  effort; at `low` with 80,000 it answered in 262 s with 34.7K tokens. GLM-5.3 at `low` was about four times faster
  and is the fallback if the pilot's calls run too long.
- **No worktrees or branches.** Each attempt is a file in the campaign folder, made into a commit with git plumbing
  (private index, `commit-tree`) only because the cluster's revision check, ledger and ncu report names key on a
  SHA; refs under `refs/campaign/` keep those commits. Prompts read an export of the base commit. Why: simpler, and
  about 100 kernels would otherwise mean 100 worktrees and branches in the team's repository.
- **Optimize at L and report at L, as `docs/sample_sc_triton.md` does** (identical on upstream main, 2026-12-06).
  Each iteration is timed and profiled at preset L (S only validates); the best kernel and our hand-guided one get
  the protocol's measurement (`run-framework -p L -d fp32-if-allowed -r 20`) into a canon.db, beside the CPU baseline
  at L. Why: the protocol reports at L against a baseline at L, so XL would also need an XL baseline; and M fits in
  the 32 MiB L2 for 23 kernels while L does not, so tuning at M can mislead. The timing jobs of 2026-12-06 put the
  campaign at about 12.4 GPU hours of 200 (about 79 s per iteration, 105 kernels times 5
  iterations, plus 0.9 h for the report runs). The pilot (campaign `trial1`, hotspot, 2026-12-06) took 371 s of GPU
  job over five iterations plus 33 s for the report, 44 minutes in all, and 30 minutes of LLM calls (242K completion
  tokens at effort `low`, one reply at 67.7K of the 80K budget). A failed attempt stops after S, so its job is short.
  If hotspot is typical, the campaign is about 12 GPU hours (18 if every iteration passes) and, with three workers,
  about a day of wall time, set by the LLM calls. Result: 21.15 ms at iteration 1, 20.47 ms reported (92% of the
  DRAM roof from the start); both temporal-blocking attempts failed validation.
- **The prompt is fitted to one-shot calls** (`api_loop.RULE_EDITS`, `campaign_prompt`), leaving
  `kernel-implementer.md` untouched: the rules lose what the model cannot do (run the tests, write a report) and
  internal jargon, and say that a module without CuPy calls has no `Library:` line (the pilot's first attempt wrote
  `Library: none`, which the library test refuses); iteration 1 states the goal and the number of attempts; and the
  material every kernel shares (harness guide, helpers, example kernel) comes first, so a server that caches prompt
  prefixes reuses about 53K of the 58K characters across kernels (4.8K before). `cached_tokens` in the logs shows
  whether the Swiss AI platform does.
- **Nothing expensive runs twice after a disconnect.** Each reply is saved the moment it arrives
  (`iter<i>/call<k>.json`), the GPU job the moment it ends (`gpu.out`, `gpu.json`) and the re-measurements
  (`report.json`, `reference.json`); commits are dated like the base, so a resumed iteration remakes the same SHA
  and reuses its job. Only the cheap steps (commit, sync, static tests, roofline) are redone.
- **Every result also goes to a shared PostgreSQL database** (`campaign_db.py`, `run --db`; Neon in practice), and
  the database hands out the kernels. Why: the analysis should be possible by SQL alone, across campaigns and
  people, and teammates can add their own cluster accounts (each has its own 200 GPU hours and job limit) without
  splitting the kernel list by hand. The campaign folder stays the record a run resumes from; uploads are idempotent
  and best effort, so an outage of the database costs no work, while claims are not: no kernel runs unclaimed, so no
  kernel runs twice. Settings and prompt hash must match across runners. Prompt texts and reasoning are uploaded only
  with `--db-texts` (the prompts quote the canary-marked NumPy references and the database is a third-party
  service); by default a call keeps its reply and the hashes of its prompt parts. A released kernel restarts from
  iteration 1 elsewhere: taking over another runner's iterations would need their commits, which stay in that
  runner's repository.
- **Check of the final code** (campaign `trial2`, arc_distance, one iteration, `run --db`, 2026-12-06): ok at the
  first attempt, 4.068 ms at L (95% of the DRAM roof), 4.073 ms reported; 84 s of LLM call (18.8K prompt tokens,
  11.1K completion of which 9.5K reasoning), a 115 s GPU job, 5 min 11 s for the iteration. Every row reached Neon.
  The Swiss AI platform reports `reasoning_tokens` and caches prompt prefixes: the call's usage shows
  `created_cache_tokens` 18,816 of 18,822 (`cached_tokens` 0 on this first call), so the shared-first prompt order
  should be read from cache by later calls. The first sync into a new worker checkout took 88 s (the venv);
  later syncs are incremental.
- **Joining is one command** (`run --db --campaign <name>`), documented for people and their agents in
  `docs/triton_pipeline/api-campaign.md` and the `/api-campaign` skill: a setting flag left out takes the campaign's
  recorded value (an explicit different one is still refused), and `CAMPAIGN_RUNNER` can sit in keys.env. Why:
  teammates' agents should join without copying the owner's settings by hand, and two people with the same login
  name must not share claims.
- **`api_campaign.py check` tests the three services a runner needs** (the Neon database, the LLM platform with the
  campaign's model, and the cluster: ssh, the `dphpc` Slurm account, current tools) and prints the fix for each
  failure, without printing a secret. The guide and the `/api-campaign` skill run it before joining. Why: a
  teammate's agent should find a missing key or a broken ssh setup before a run, not an hour into one.
- **Kernels go `pending` → `running` → `done` in the database, with a heartbeat, and runs carry a version tag.**
  A run probes the queue, marks the next kernel nobody runs as `running` (atomically), runs it and marks it `done`.
  Each upload refreshes a heartbeat; a `running` kernel silent for 3 hours is taken over and restarted. Why: a
  teammate's laptop that dies mid-run must not hold its kernel forever, and one iteration uploads every few
  minutes, so 3 hours never catches a live run. The version tag (`--version`, `v1` from 2026-12-06) is recorded on
  the campaign, kernel and iteration rows, so the analysis can compare pipeline versions in one database; a new
  prompt, tool set or setting is a new campaign with the next tag. Asked for by emirtom.
- **The report keeps its 20 timed runs, with a confidence interval, and LLM-vs-ours is decided by intervals, not a
  ratio** (checked against Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems", SC15). The
  report step prints the canon row it wrote (`CANON` line: the 20 CUDA-event times), so the folder, `report.json`
  and Neon keep them, with the median and a distribution-free interval (6th and 15th of 20 sorted times, coverage
  0.959). The comparison with our hand-guided file is `llm_faster`/`ours_faster` only when the two intervals do not
  overlap, beside a Mann-Whitney p-value and the speedup with the intervals' bounds. Every job prints `gpu state`
  lines (clocks, power, temperature, throttle reasons) and the driver is stored. The guide's "How we measure" is the
  methods note, and its SQL no longer averages % of roof. Why: the paper asks for nonparametric intervals for
  nondeterministic times, sound comparisons, a documented setup and no averaged ratios. Found on the way: the
  harness's printed median (`report_ms`, and every iteration's L median) is the host clock's upper-middle value,
  while canon's median is the CUDA-event median of the same calls (20.47 vs 20.38 ms for trial1's hotspot); the
  results now use the CUDA-event median and label the printed one. `ds-flash-1` stays `v1`: its prompt hash is
  unchanged and no report had been measured under the old code. Repeating the campaign over LLM seeds is left to
  the group (STATUS, open questions). Checked on the cluster (campaign `trial3`, version `trial`, jacobi_1d, one
  iteration, 2026-12-07): the LLM's kernel failed validation, our file's reference job kept its 20 CUDA-event times
  (median 37.263 ms, interval 37.255-37.281 ms; printed host-clock median 37.342 ms), and the `gpu state` lines
  parsed (SM 2565 of 3090 MHz after the timed step); all of it reached Neon. The comparison itself ran only in the
  tests (no ok kernel in the check). Asked for by emirtom.
- **Initializer by module name; a way to finish up (2026-12-07).** The prompt read each kernel's initializer as
  `<kernel>.py`, but 13 campaign kernels keep an older module name (`module_name` in the manifest, e.g.
  `dwt2d_daubechies` → `daubechies_dwt2d.py`), so they crashed before the first LLM call (`dwt2d_daubechies` in
  `ds-flash-1`). The initializer is now `<module>.py`, and a kernel without one (`particle_drift_kick`, whose inputs
  the harness fills from the manifest's `args`) says so. The prompt template still titles the section
  `{kernel}.py`: changing it would change the prompt hash and split `ds-flash-1`, which stays `v1` (hash
  dfe3d7d9e1cf); the 13 kernels see their real initializer under their folder's name. A crashed kernel stays
  `running` in Neon under its runner, so that runner's next run takes it back first (anyone else's after 3 hours).
  `touch FINISH` (or `run --finish`) ends a run without cutting a kernel short: the kernels in hand and the
  runner's unfinished ones finish, no new one is taken. Why: STOP pauses mid-kernel, and someone leaving for the
  day wants whole kernels. Asked for by emirtom.
