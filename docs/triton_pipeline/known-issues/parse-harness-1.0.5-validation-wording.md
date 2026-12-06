# parse_harness.py recorded a failed comparison under HPCAgent-Bench 1.0.5 as UNVALIDATED, and a failed later call as SUCCESS

Status: resolved on 2026-12-06 (branch `justus/api-automization`, not yet on `main`); needs `deploy_tools.sh` on each person's cluster folder

- **What happens:** with `-e` (ignore errors), 1.0.5 prints a failed comparison as
  `Triton - default: vs auto: T: numeric mismatch: ...` and never `VALIDATION FAILED`, so `parse_harness.py` found
  no failure, saw a median and wrote `status: UNVALIDATED`, with the median line as the reason. A later call that
  disagrees (`later call did not validate`) after the first call's `validation: SUCCESS` was recorded as `SUCCESS`.
- **Evidence:** API campaign `trial1`, hotspot attempt 2 (sha `08e387e5`), preset S: 1603 of 65536 elements
  mismatched, max rel error 1.033e-02; the ledger row says UNVALIDATED and the campaign called it `error`.
- **What we do:** `parse_harness.py` treats a `: vs <oracle>: ` line, `Failed to run ... validation.` and
  `did not validate` as FAILED and quotes that line as the reason; `api_loop.classify` also reads the comparison
  line, so outputs from before the deploy are classified right. Tests in `tests/test_api_campaign.py`.
- **Open:** ledger rows written before the fix with status UNVALIDATED (or SUCCESS with a failed later call) may be
  failed validations; check them before quoting them.
