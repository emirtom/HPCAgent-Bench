# Running or joining the API campaign

This is the step-by-step guide for a person or their coding agent to run the API campaign or join one someone else
started. The tools live outside `main`, on the branch of the campaign's tools commit: `emre/improve-pipeline` for
`ds-low-v3b` (version v3b) and later, `justus/api-automization` for the campaigns before it. The full reference is the "API
campaign" section of [the tools README](../../helpers/scripts/triton_pipeline/README.md#the-api-campaign); the
reasons behind each choice are in [the campaign decision](decisions/2026-12-06-api-campaign.md).

## What it does

One model writes a Triton kernel for each scientific kernel the student cluster can run, in five attempts per
kernel. Each attempt sees what was measured for the earlier ones. Everything runs on your machine except the GPU
work, which runs on your student-cluster account. For each kernel, in sequence:

1. **Claim.** The worker probes the shared Postgres database (Neon), takes the next kernel nobody runs and marks
   it `running` under your name, in one step, so nobody else gets it.
2. **Prompt.** Iteration 1 gets the harness guide, helpers, an example kernel, the task, the kernel's NumPy
   reference and manifest; from v3 on, the system message ends with the knowledge base `prompt/knowledge.md`. From
   iteration 2 on, the prompt adds the best kernel so far with its medians, its roofline row and its Nsight Compute
   digest, the latest attempt (its log, and its code as a diff against the best), and a table of every attempt.
3. **One LLM call** (Swiss AI platform). The reply is a `## Hypothesis` paragraph and one Python module.
4. **Commit and sync.** The module becomes a commit (git plumbing, no checkout or branch), synced to your cluster
   checkout `<campaign>-w<k>`.
5. **Static tests** on the login node (no state between calls, library rule). A refused module gets one free retry.
6. **One GPU job**: validate at S, time at L, profile at L with ncu.
7. **Roofline**: where the kernel sits against the RTX 5060 Ti's DRAM, L2 and compute roofs.
8. **Save and upload.** The iteration is written to the campaign folder and uploaded to the database. Then the
   next iteration starts at step 2.
9. **After five attempts**, the best kernel is measured once more in a fresh job (the course's protocol at L: 20
   timed runs, their median and its confidence interval). For the 14 kernels that have our hand-guided file, that
   file is measured the same way and compared. Then the kernel is marked `done` with its results.

Up to three kernels run at a time (`--workers`, at most 3: the cluster takes three submitted jobs per student and
runs one). The other workers make their LLM calls while one job runs. One iteration takes about 5 to 10 minutes;
one kernel takes 30 to 45 minutes.

## One-time setup

1. **Student cluster.** You need a student-cluster account with the `dphpc` Slurm account (from the course), and
   ssh with key login under the alias `student-cluster`. If you have no key yet, run `ssh-keygen -t ed25519`. Then
   add this to `~/.ssh/config`, with the login node's name from the course's cluster page:

   ```text
   Host student-cluster
       HostName <the cluster's login node>
       User <your cluster user>
       IdentityFile ~/.ssh/id_ed25519
   ```

   Run `ssh-copy-id student-cluster` once (it asks for your cluster password; the user types it, never the agent).
   After that, `ssh student-cluster true` must succeed without a prompt.
2. **Your machine.** macOS or Linux (on Windows, WSL), with `git` and [uv](https://docs.astral.sh/uv/) (install
   it with `curl -LsSf https://astral.sh/uv/install.sh | sh`, or `brew install uv`). uv fetches Python 3.12 and the
   database driver itself. Keep the machine awake and online during a run (on a Mac, run under `caffeinate -i`).
3. **The code.** Clone the fork `emirtom/HPCAgent-Bench` from GitHub, then run `git checkout emre/improve-pipeline`
   in it (for a campaign before v3, `justus/api-automization`). Use the commit the campaign was started from: if
   yours builds another prompt, `run` refuses and names the commit. Already set up for an earlier campaign? Check out
   the branch, `git pull`, rerun `deploy_tools.sh` (step 6) and `check` (step 7), then join.
4. **`site.env`.** In `helpers/scripts/triton_pipeline/`, `cp site.env.example site.env` and set `PIPELINE_ROOT`
   to `/scratch/users/<your cluster user>`. The file is git-ignored.
5. **`keys.env`.** In the same folder, `cp keys.env.example keys.env`, `chmod 600 keys.env`, then fill in:
   - `SWISSAI_RESEARCH_API_KEY=` with your own key for the Swiss AI research platform. Get it from the platform's
     serving page (the link is in the tools README, section "The LLM provider layer").
   - `CAMPAIGN_DATABASE_URL=` with the Neon connection string. Either the campaign's owner sends it to
     you privately, or they invite you to the Neon project `hpcagent-api-campaign` and you copy the **pooled**
     string from the console's Connect dialog.
   - `CAMPAIGN_RUNNER=` with your name (it owns your claims, and must differ from everyone else's).

   The file is git-ignored. Agents: never print, echo, paste or commit its values. Check a value is there with
   `grep -c '^CAMPAIGN_DATABASE_URL=.' keys.env`, not by reading the file.
6. **Cluster tools.** From the repository root, run `bash helpers/scripts/triton_pipeline/deploy_tools.sh` once
   (again after pulling changes to the tools). It makes your folders under `PIPELINE_ROOT` (tools, ledger, ncu
   reports, checkouts), installs uv there if it is missing, and copies the cluster-side scripts.
7. **Check all three connections** (it prints no secret and changes nothing):

   ```bash
   uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/api_campaign.py check --campaign <campaign>
   ```

   Every line must start with `OK`:

   ```text
   OK   Neon: campaign <campaign>: 105 kernels, done 12, pending 90, running 3; you run as <you>
   OK   LLM platform: swissai key works, CSCS-Inference/deepseek-ai/DeepSeek-V4.1-Flash-1017-batch available
   OK   Cluster: ssh student-cluster works, account dphpc, tools current
   ```

   A `FAIL` line says what to fix: a missing or wrong connection string, a key that is missing or cannot use the
   campaign's model, ssh, a missing `dphpc` account, or old cluster tools (step 6).
8. **GPU smoke test.** From the repository root, set `T=helpers/scripts/triton_pipeline`, then run
   `bash $T/sync.sh . smoke` and `bash $T/gpu.sh smoke $(git rev-parse HEAD) jacobi_1d S`. The output must include
   `REVISION CHECK OK` and `validation: SUCCESS`. The first sync takes a few minutes: it copies the repository to
   your scratch folder and installs torch and Triton into uv's cache there. Each worker's checkout reuses that cache.

## Join a running campaign

Ask the owner for the campaign's name, then run from the repository root:

```bash
caffeinate -i uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/api_campaign.py run --db --campaign <campaign>
```

That is the whole command (drop `caffeinate -i` on Linux). The kernel list and every setting (model, reasoning
effort, token budget, iterations, sizes, base commit) come from the database; `uv` installs the database driver.
Don't pass setting flags: a different value is refused. It runs until the queue is empty, then prints the
campaign's progress. Your results stay in `$PIPELINE_RESULTS/api-campaign/<campaign>/` (default
`~/triton-results/...`) and in the database.

## Which kernels run, and in what order

Nobody picks kernels by hand while a campaign runs. The owner's `select` builds the list once: every kernel the
student cluster can run (no BLAS work, no sparse inputs), plus the 14 kernels that have our hand-guided file
(regenerated from scratch for comparison), ordered dwarf by dwarf in turn so early results cover every dwarf. The
owner can edit `kernels.txt` before the first `run --db`; that run copies the list and its order into the
database. Each kernel's status there goes `pending` → `running` (with the runner's name, host and a heartbeat that
every upload refreshes) → `done`; `infra_error` marks one stopped by an outage. A worker takes, in this order:

1. its own unfinished kernels (a restarted run resumes them at their next iteration);
2. in queue order, the first kernel that is `pending`, or that is `running` or `infra_error` with no heartbeat for
   3 hours. Its runner has stopped (a closed laptop, a crash), so the kernel restarts from iteration 1 here.

A kernel someone gave back with `release` returns to `pending` at its place in the queue.
To run a particular set of kernels, start a separate campaign with its own name and `kernels.txt`.

## While it runs

- **Watch:** each event is one line on the terminal and in `campaign.log` in the campaign folder. Per kernel,
  `log.md` shows every iteration. `api_campaign.py status --campaign <campaign>` lists your kernels. For the whole
  campaign, everyone's kernels included, run `campaign_watch.py --campaign <campaign> --baseline <older campaign>`
  (same `uv run` prefix) and open http://127.0.0.1:8765: a page that reloads every minute, with each kernel's
  attempts, best time, report and comparison to our file beside the baseline's. It only reads the database.
- **Pause:** `touch STOP` in the campaign folder, or press Ctrl-C once. It stops after the current iterations and
  loses nothing. Ctrl-C twice quits at once and loses at most the steps in flight.
- **Resume:** run the same command again. It continues your unfinished kernels first, at their next iteration, and
  never redoes a saved LLM reply or GPU job.
- **Finish up:** `touch FINISH` in the campaign folder. Every kernel in hand runs to the end (all its iterations
  and the report), no new kernel is taken, and the run ends. To start a run that only finishes your unfinished
  kernels (after a pause, say), add `--finish` to the run command. Unlike a pause, nothing is left half done.
- **One kernel at a time:** add `--max-kernels 1` (or any number) to stop after that many kernels.
- **Stop for good:** pause, then give your unfinished kernels back so others can take them (they restart from
  iteration 1 elsewhere):
  `uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/api_campaign.py release --campaign <campaign>`.

## When the tools change

The owner says when the campaign's tools commit changes (a fix to the tools that keeps the prompt). Then everyone:
pauses, runs `git pull`, reruns `deploy_tools.sh` and `check`, and resumes with the same command. If the prompt
changed, `run` refuses with "these tools build another prompt": that is a new campaign with the next version tag.
Pull promptly: clients on different commits recreate the database's views in turn, so one of them always has the
older columns.

## Rules for agents

- Run one `run` per person at a time, and never two with the same `CAMPAIGN_RUNNER`.
- Never edit the prompt or tool files during a campaign, never pass `--force` on a shared campaign, and never edit
  `kernels.txt` of a `--db` campaign (the queue lives in the database).
- Commit or push nothing unless your user asks. Never push to `main`.
- Never print or share `keys.env` values. Never put the connection string on a command line or in a log.
- Don't delete a campaign folder that still has running kernels: `release` first.
- The GPU budget is per account (200 hours, one job at a time). The whole campaign is about 12 to 18 GPU hours,
  shared among everyone who joins.

## When something goes wrong

| Message | Meaning | What to do |
|---|---|---|
| `check` prints `FAIL` | one connection is missing or wrong | Fix what the line says, then run `check` again |
| `no database: put CAMPAIGN_DATABASE_URL=...` | keys.env has no connection string | Ask the owner for it, then add it to keys.env |
| `these tools build another prompt than campaign ...` | your checkout differs from the campaign's tools | `git checkout <commit it names>`, then rerun |
| `campaign.json has X=..., this run ...` | you passed a setting flag | Drop the flag |
| `preflight: ...` | the cluster tools are old or missing | Run `deploy_tools.sh`, then rerun |
| `database upload failed, retried later` | Neon was unreachable for a moment | Nothing: the next upload catches up |
| `database: no claim after several tries` | the database stayed unreachable | Check your connection, then rerun |
| `pausing: 3 kernels in a row stopped on infrastructure errors` | ssh, the cluster or the API is down | Read the kernels' `commands.log`, fix the cause, then rerun |
| `not uploaded, the database has it running or finished by another runner` | a stale local folder (someone took the kernel over) | Nothing |

## Look at the results

Every iteration, call, profiled launch and re-measurement is in the database (schema `campaign`). The views
`iteration_results` and `kernel_results` have one row per iteration and per kernel. Any Postgres client works
(`psql "$CAMPAIGN_DATABASE_URL"`, the Neon console's SQL editor, or psycopg):

```sql
SELECT kernel, status, runner, outcomes, best_ms, report_median_ms, report_ci_low_ms, report_ci_high_ms,
       completion_tokens, gpu_seconds
FROM campaign.kernel_results WHERE version = 'v1' ORDER BY kernel;

-- The LLM's best kernel against our hand-guided file (the 14 kernels that have one):
SELECT kernel, report_median_ms, reference_median_ms, llm_vs_ours, speedup_llm_vs_ours, speedup_low, speedup_high,
       mann_whitney_p
FROM campaign.kernel_results WHERE version = 'v1' AND llm_vs_ours IS NOT NULL ORDER BY kernel;

-- Per dwarf: the share of ok iterations, the median % of roof (a ratio: never averaged) and the GPU hours (a cost:
-- summed).
SELECT dwarf, count(*) FILTER (WHERE outcome = 'ok') * 1.0 / count(*) AS ok_share,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY roof_pct) AS median_roof_pct,
       sum(gpu_seconds) / 3600 AS gpu_hours
FROM campaign.iteration_results WHERE campaign = '<campaign>' GROUP BY dwarf ORDER BY ok_share;
```

Summarize the way [How we measure](#how-we-measure) says: add up costs (tokens, seconds, GPU hours); give medians and
the spread of rates, percentages and speedups, never their arithmetic mean; and say so where a geometric mean of
speedups is used, with every kernel's speedup beside it.

`api_campaign.py summarize --campaign <campaign>` also writes `summary.csv` and `iterations.csv` from your own
folder.

## How we measure

The setup and the statistics, following Hoefler and Belli, "Scientific Benchmarking of Parallel Computing Systems"
(SC15). Cite this section with the results.

- **Machine.** One NVIDIA GeForce RTX 5060 Ti per job on the student cluster, held by the job alone (Slurm,
  `--gpus 5060ti:1`). Every job prints and the database keeps the node, the GPU, the driver, the torch, CUDA and
  Triton versions, and `gpu state` lines: SM and memory clocks with their maxima, power draw and limit, temperature,
  persistence and compute mode, and throttle reasons, once idle and after each timed step. Clocks are not locked (no
  root on the cluster): the GPU runs at its own boost clocks, and the state lines show what they were.
- **Inputs and correctness.** The harness's fixed-seed inputs at preset L, the same for every version of a kernel.
  Precision is fp32-if-allowed (float32 where the kernel's manifest allows it, else float64). Each measurement
  validates against the NumPy reference on the first call and on a later call.
- **Timer.** Each timed call is synchronized before and after. The harness records two series: the host clock around
  the call (`perf_counter`) and CUDA events (device time). One untimed warm-up call comes first (it runs Triton's
  autotuning). Calls follow each other with no cache flush, so caches are warm.
- **Iterations (selection only).** Each iteration validates at S (3 timed calls) and times at L (10 timed calls). Its
  L median is the host-clock series' middle value; it ranks the five attempts and feeds the next prompt. It is
  descriptive: `best_ms` and `speedup_best_vs_iter1` are that series, chosen as the best of five, so they favor the
  winner.
- **Report (the result).** The best kernel is measured again in a fresh job: 1 warm-up and 20 timed calls
  (`run-framework -r 20`). The result is the median of the 20 CUDA-event times (`report_median_ms`), with a
  distribution-free confidence interval for the median (`report_ci_low_ms` to `report_ci_high_ms`: the 6th and 15th
  of the 20 sorted times, which cover the median with probability 0.959; no normality assumed). The 20 times are kept
  (`measurements.reps_ms`). `report_ms` is the harness's printed host-clock median, kept for the older trials.
- **Ours vs the LLM's.** For the 14 kernels with our hand-guided file, that file (at the campaign's base commit) is
  measured the same way in its own fresh job. `llm_vs_ours` is `llm_faster` or `ours_faster` when the two
  intervals do not overlap, else `overlap`. `mann_whitney_p` is the two-sided Mann-Whitney U test on the two sets of
  20 times, and `speedup_llm_vs_ours` is our median over the LLM's, with the bounds the intervals give. These capture
  the run-to-run noise within one job each, not a difference between jobs or nodes (`same_node` and `same_driver` in
  `kernels.comparison` say whether the two jobs matched). Every speedup names its base: our file, or iteration 1,
  with both absolute times beside it.
- **Profiles.** Nsight Compute runs on one call after JIT and autotuning, with `--clock-control none` (the GPU's own
  clocks, as in timing) and `--cache-control all` (caches flushed before each kernel, unlike the warm-cache timing).
  The roofline places each version against the DRAM, L2 and compute peaks `peaks.py` measured on this GPU, so every
  kernel's % of roof is against a measured upper bound.
- **The model's variability.** Each kernel gets one sample of the model (temperature 0.7, a fixed seed per kernel
  and iteration that the platform may ignore). Claims about the model are therefore descriptive, per kernel. Whether
  to repeat campaigns over seeds is an open question for the group.
- **Reporting.** Report every kernel in the campaign, failures included, or say why a subset is shown.

## Start a new campaign (owner)

```bash
T=helpers/scripts/triton_pipeline
uv run --no-project --python 3.12 $T/api_campaign.py select --campaign <campaign>   # writes kernels.txt: review it
caffeinate -i uv run --no-project --python 3.12 $T/api_campaign.py run --db --campaign <campaign> \
    --model CSCS-Inference/deepseek-ai/DeepSeek-V4.1-Flash-1017-batch --temperature 0.7 \
    --max-tokens 80000 --reasoning-effort low
```

The first `run --db` records the settings, the version tag and the kernel list in the database.

**Versions.** Every campaign has a version tag (`--version`, default `v1`), recorded in campaign.json and on the
campaign, kernel and iteration rows, so results of different pipeline versions stay apart in one database
(`WHERE version = 'v1'`). A campaign keeps its version, as it keeps its other settings. When the prompt, the tools
or the settings change, start a new campaign with the next tag (`--version v2`). Everyone else joins with the
command above.

**Independent attempts.** `--independent` gives every attempt attempt 1's prompt and no feedback, so a kernel's result
is the best of `--iterations` samples
([decisions/2026-12-14-independent-attempts.md](decisions/2026-12-14-independent-attempts.md)). It is recorded like the
other settings. Join such a campaign only from tools that have the flag: older ones ignore it.

**Ablations.** `--no-profile` hides the roofline and the ncu digest from later attempts, `--no-knowledge` leaves the
knowledge base out of the system message, and `--errors-only` shows later attempts code and errors but no time, profile or
ranking. Everything is still measured and recorded
([decisions/2026-12-24-ablations.md](decisions/2026-12-24-ablations.md)). `ablations.sh` runs the five campaigns.

To give someone access, share the connection string privately (never in the repository or a chat
log), or add them to the Neon project `hpcagent-api-campaign` and let them copy it from the console.
