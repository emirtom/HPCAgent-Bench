---
name: api-campaign
description: Run, join, watch, pause, resume or analyze the API campaign (one model writing Triton kernels for every scientific kernel, five profiler-fed attempts each, shared through a Neon Postgres database). Use when the user says "join the campaign", "run the API campaign", "start a campaign", "release my kernels", asks about campaign progress or results, or runs /api-campaign [campaign].
---

# API campaign

Follow `docs/triton_pipeline/api-campaign.md` step by step: it is the whole procedure (setup, the one join
command, pausing and resuming, the rules, error messages, SQL for the results). The argument, if given, is the
campaign's name.

Before running anything:

1. Check the branch holds the campaign's tools commit and the working tree is clean: `emre/improve-pipeline` for
   `ds-low-v3b` (v3b) and later, `justus/api-automization` for earlier campaigns (the tools are not on `main`).
2. Run `uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/api_campaign.py check --campaign <name>`.
   It tests Neon, the LLM platform and the cluster without printing secrets. For each `FAIL` line, tell the user
   which setup step of the guide fixes it. Also check `grep -c '^CAMPAIGN_RUNNER=.' keys.env` prints 1 (in that
   folder). The user fills keys.env in themselves: never ask them to paste a key or connection string into the
   chat.
3. A run lasts hours: start it in the background (or ask the user to start it in a terminal that stays open, with
   `caffeinate -i` on a Mac), and report from `campaign.log` instead of waiting on it.

For results, query the database as the guide's "Look at the results" shows, and follow its "How we measure"
section: report the report medians with their confidence intervals, compare to our files by `llm_vs_ours` (not by
a bare ratio), add up costs, and never average ratios or percentages. Treat `best_ms` and the best-vs-iteration-1
speedup as descriptive (chosen as the best of five).

Never pass setting flags when joining, never use `--force` on a shared campaign, and commit or push nothing unless
the user asks.
