---
name: api-campaign
description: Run, join, watch, pause, resume or analyze the API campaign (one model writing Triton kernels for every scientific kernel, five profiler-fed attempts each, shared through a Neon Postgres database). Use when the user says "join the campaign", "run the API campaign", "start a campaign", "release my kernels", asks about campaign progress or results, or runs /api-campaign [campaign].
---

# API campaign

Follow `docs/triton_pipeline/api-campaign.md` step by step: it is the whole procedure (setup, the one join
command, pausing and resuming, the rules, error messages, SQL for the results). The argument, if given, is the
campaign's name.

Before running anything:

1. Check the branch is `justus/api-automization` (the tools exist only there) and the working tree is clean.
2. Check the one-time setup without printing secrets: `ssh student-cluster true`; `helpers/scripts/triton_pipeline/site.env`
   exists; `grep -c '^SWISSAI_RESEARCH_API_KEY=.' keys.env`, `grep -c '^CAMPAIGN_DATABASE_URL=.' keys.env` and
   `grep -c '^CAMPAIGN_RUNNER=.' keys.env` (in that folder) each print 1. If something is missing, tell the user
   which step of the guide to do. The user fills keys.env in themselves: never ask them to paste a key or connection
   string into the chat.
3. A run lasts hours: start it in the background (or ask the user to start it in a terminal that stays open, with
   `caffeinate -i` on a Mac), and report from `campaign.log` instead of waiting on it.

Never pass setting flags when joining, never use `--force` on a shared campaign, and commit or push nothing unless
the user asks.
