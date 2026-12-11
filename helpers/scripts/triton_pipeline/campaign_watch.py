#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2"]
# ///
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A live page of one API campaign against a baseline campaign, read from the shared database.

    uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/campaign_watch.py \
        --campaign ds-low-v4 --baseline ds-low-full

then open http://127.0.0.1:8765 (``--port``). The page reloads itself every ``--refresh`` seconds (default 60) and
reads the database at most that often, however many tabs are open. It only reads (a read-only transaction), listens
on 127.0.0.1 only, and the connection string (``CAMPAIGN_DATABASE_URL``, exported or in keys.env) never reaches the
page.

The comparison is at matched attempts: a kernel the campaign has run n attempts of is set against the baseline's
first n attempts of the same kernel, so the numbers are fair while the campaign runs. The summary counts outcomes,
kernels validated, recoveries (a failure followed by a pass) and regressions (a pass followed by a failure); speed is
the per-kernel ratio of best L medians (baseline over campaign; > 1 means the campaign is faster), reported as a
median and counts, never averaged, and, once both have reports, the verdict of their non-overlapping 95.9 %
intervals. One row per kernel in queue order follows.
"""

import argparse
import contextlib
import datetime
import decimal
import html
import http.server
import itertools
import os
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any

# Sibling tool: this folder is on sys.path when the tools run as scripts.
import campaign_db
import psycopg

ROWS = """
SELECT r.kernel, r.dwarf, r.status, r.runner, r.best_iteration, r.report_median_ms, r.report_ci_low_ms,
       r.report_ci_high_ms, r.gpu_seconds, r.completion_tokens, k.position
FROM {s}.kernel_results r JOIN {s}.kernels k USING (campaign, kernel)
WHERE r.campaign = %s
"""
#: The NUMA refusal (known-issues/job-baseline-uneven-numa-split.md, fixed in gpu_run.sh from v3b on) failed
#: attempts of ds-low-full for a reason outside the kernel: they count as "infra", not as the model's failures.
NUMA = "NUMA domains of unequal size"
ITERS = (
    "SELECT kernel, iteration, CASE WHEN outcome <> 'ok' AND strpos(coalesce(error, ''), %s) > 0 THEN 'infra' "
    "ELSE outcome END AS outcome, target_ms, gpu_seconds FROM {s}.iterations WHERE campaign = %s"
)
SETTINGS = "SELECT iterations, version, created FROM {s}.campaigns WHERE campaign = %s"

#: Outcome -> (cell color, legend label). Colors stay distinguishable for the common color-vision deficiencies.
OUTCOME_STYLE = {
    "ok": ("#1b7f3b", "ok"),
    "validation_failed": ("#e08a00", "validation failed"),
    "error": ("#c62828", "error"),
    "timeout": ("#6a3fa0", "timeout"),
    "static_failed": ("#6b6b6b", "static tests"),
    "no_code": ("#6b6b6b", "no code"),
    "module_state": ("#6b6b6b", "module state"),
    "infra": ("#b0b0b6", "infra (NUMA bug, not the model)"),
}
#: Summary rows: label and the outcomes they count.
GROUPS = (
    ("ok (validated)", ("ok",)),
    ("validation failed", ("validation_failed",)),
    ("error", ("error",)),
    ("timeout", ("timeout",)),
    ("refused before the GPU (static tests, no code, module state)", ("static_failed", "no_code", "module_state")),
    ("infra: the NUMA bug, not the model", ("infra",)),
)

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="{refresh}">
<title>{title}</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; margin: 24px; color: #1d1d1f; background: #fff; }}
@media (prefers-color-scheme: dark) {{ body {{ color: #e8e8ea; background: #161618; }}
  th {{ background: #222226 !important; }} td, th {{ border-color: #333 !important; }} .muted {{ color: #9a9aa0 !important; }} }}
h1 {{ font-size: 20px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 24px 0 8px; }} .muted {{ color: #6b6b70; }}
table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; }}
table.wide {{ width: 100%; }}
th, td {{ border-bottom: 1px solid #e3e3e6; padding: 5px 10px; text-align: left; white-space: nowrap; }}
th {{ position: sticky; top: 0; background: #f6f6f8; font-weight: 600; }}
td.num, th.num {{ text-align: right; }} th.group {{ text-align: center; }}
.strip {{ display: inline-flex; gap: 2px; vertical-align: middle; }}
.cell {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
.empty {{ border: 1px solid #8886; width: 10px; height: 10px; }}
.later {{ opacity: 0.3; }}
.best {{ outline: 2px solid currentColor; outline-offset: 1px; }}
.sep {{ border-left: 2px solid #8886; }}
.legend span {{ margin-right: 12px; }} .err {{ color: #c62828; }}
</style></head><body>
<h1>{title}</h1>
<div class="muted">{subtitle}</div>
{body}
</body></html>
"""


def fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return html.escape(str(value))


def share(part: int, whole: int) -> str:
    return f"{part} <span class='muted'>({100 * part / whole:.0f} %)</span>" if whole else str(part)


def interval(median: object, low: object, high: object) -> str:
    if median is None:
        return "–"
    return f"{fmt(median)} <span class='muted'>[{fmt(low)}–{fmt(high)}]</span>"


def strip(outcomes: Sequence[str], iterations: int, best: int | None, matched: int | None = None) -> str:
    """One cell per attempt; with ``matched``, the attempts past it are faded (outside the matched comparison)."""
    cells = []
    for i in range(iterations):
        if i < len(outcomes):
            color, label = OUTCOME_STYLE.get(outcomes[i], ("#6b6b6b", outcomes[i]))
            cls = (
                "cell" + (" best" if best == i + 1 else "") + (" later" if matched is not None and i >= matched else "")
            )
            title = f"attempt {i + 1}: {label}" + (" (best)" if best == i + 1 else "")
            cells.append(f"<span class='{cls}' style='background:{color}' title='{html.escape(title)}'></span>")
        else:
            cells.append(f"<span class='cell empty' title='attempt {i + 1}: not run yet'></span>")
    return f"<span class='strip'>{''.join(cells)}</span>"


def status(row: Mapping[str, Any]) -> str:
    text = html.escape(row["status"] or "–")
    if row.get("runner") and row["status"] in ("running", "infra_error"):
        text += f" <span class='muted'>({html.escape(row['runner'])})</span>"
    return text


def best_of(its: Sequence[Mapping[str, Any]]) -> tuple[int | None, float | None]:
    """The fastest validated attempt: (iteration, L median), or (None, None)."""
    ok = [i for i in its if i["outcome"] == "ok" and i["target_ms"]]
    if not ok:
        return None, None
    b = min(ok, key=lambda i: i["target_ms"])
    return int(b["iteration"]), float(b["target_ms"])


def first_ok(its: Sequence[Mapping[str, Any]]) -> int | None:
    return next((int(i["iteration"]) for i in its if i["outcome"] == "ok"), None)


def summarize(runs: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Counts over the given kernels' attempt lists."""
    out: dict[str, Any] = {"attempts": sum(len(r) for r in runs), "kernels": len(runs)}
    for label, kinds in GROUPS:
        out[label] = sum(1 for r in runs for i in r if i["outcome"] in kinds)
    out["validated"] = sum(1 for r in runs if any(i["outcome"] == "ok" for i in r))
    # Pairs of consecutive attempts, leaving out any pair with an infra failure (not the model's doing).
    pairs = [(a, b) for r in runs for a, b in itertools.pairwise(r) if "infra" not in (a["outcome"], b["outcome"])]
    fails = [(a, b) for a, b in pairs if a["outcome"] != "ok"]
    oks = [(a, b) for a, b in pairs if a["outcome"] == "ok"]
    out["recovered"] = (sum(1 for _, b in fails if b["outcome"] == "ok"), len(fails))
    out["regressed"] = (sum(1 for _, b in oks if b["outcome"] != "ok"), len(oks))
    out["gpu_h"] = sum(float(i["gpu_seconds"] or 0) for r in runs for i in r) / 3600
    return out


def summary(
    run: Mapping[str, list[dict[str, Any]]],
    base: Mapping[str, list[dict[str, Any]]],
    rows: Sequence[Mapping[str, Any]],
    brows: Mapping[str, Mapping[str, Any]],
    campaign: str,
    baseline: str,
) -> str:
    kernels = [k for k in run if run[k] and k in base]
    mine = summarize([run[k] for k in kernels])
    theirs = summarize([base[k][: len(run[k])] for k in kernels])
    whole = summarize([base[k] for k in (r["kernel"] for r in rows) if k in base])
    head = (
        f"<tr><th></th><th class='num'>{html.escape(campaign)}</th><th class='num'>{html.escape(baseline)}, same "
        f"attempts</th><th class='num sep'>{html.escape(baseline)}, all its attempts</th></tr>"
    )
    lines = [f"<h2>Summary over the {len(kernels)} kernels started</h2><table>", head]

    def row(label: str, a: str, b: str, c: str) -> None:
        lines.append(
            f"<tr><td>{label}</td><td class='num'>{a}</td><td class='num'>{b}</td><td class='num sep'>{c}</td></tr>"
        )

    row("attempts", str(mine["attempts"]), str(theirs["attempts"]), str(whole["attempts"]))
    for label, _ in GROUPS:
        row(
            label,
            share(mine[label], mine["attempts"]),
            share(theirs[label], theirs["attempts"]),
            share(whole[label], whole["attempts"]),
        )
    row(
        "kernels validated at least once",
        f"{mine['validated']} / {mine['kernels']}",
        f"{theirs['validated']} / {theirs['kernels']}",
        f"{whole['validated']} / {whole['kernels']} (all queued)",
    )
    for key, label in (("recovered", "a failure followed by a pass"), ("regressed", "a pass followed by a failure")):
        row(label, share(*mine[key]), share(*theirs[key]), share(*whole[key]))
    row("GPU time", f"{mine['gpu_h']:.1f} h", f"{theirs['gpu_h']:.1f} h", f"{whole['gpu_h']:.1f} h")
    lines.append("</table>")

    # Speed, descriptive: best L median at matched attempts, per kernel where both validated.
    ratios = []
    for k in kernels:
        _, a = best_of(run[k])
        _, b = best_of(base[k][: len(run[k])])
        if a and b:
            ratios.append(b / a)
    mine_rows = {r["kernel"]: r for r in rows}
    verdicts = {"faster": 0, "slower": 0, "overlap": 0}
    for k, r in mine_rows.items():
        b = brows.get(k)
        if not b or r["report_ci_low_ms"] is None or b["report_ci_low_ms"] is None:
            continue
        if r["report_ci_high_ms"] < b["report_ci_low_ms"]:
            verdicts["faster"] += 1
        elif b["report_ci_high_ms"] < r["report_ci_low_ms"]:
            verdicts["slower"] += 1
        else:
            verdicts["overlap"] += 1
    speed = ["<h2>Speed</h2><p>"]
    if ratios:
        faster = sum(1 for x in ratios if x > 1)
        speed.append(
            f"Best L median at the same attempts, {html.escape(baseline)} over {html.escape(campaign)}, where both "
            f"validated: median <b>{statistics.median(ratios):.2f}×</b> over {len(ratios)} kernels "
            f"(range {min(ratios):.2f}–{max(ratios):.2f}×); {html.escape(campaign)} lower in {faster} of them. "
            "<span class='muted'>Descriptive: each best is the lowest of up to ten 10-run medians, no interval.</span><br>"
        )
    else:
        speed.append("No kernel has validated in both at the same attempts yet.<br>")
    n = sum(verdicts.values())
    speed.append(
        f"Report measurements (fresh job, 20 timed runs, 95.9 % interval), kernels finished in both: {n}"
        + (
            f": {html.escape(campaign)} faster {verdicts['faster']}, slower {verdicts['slower']}, intervals overlap "
            f"{verdicts['overlap']}."
            if n
            else "."
        )
        + "</p>"
    )
    return "\n".join(lines + speed)


def table(
    rows: Sequence[Mapping[str, Any]],
    run: Mapping[str, list[dict[str, Any]]],
    base: Mapping[str, list[dict[str, Any]]],
    brows: Mapping[str, Mapping[str, Any]],
    iterations: int,
    campaign: str,
    baseline: str,
) -> str:
    lines = [
        "<h2>Per kernel</h2><table class='wide'><thead>",
        f"<tr><th colspan='4'></th><th class='group' colspan='4'>{html.escape(campaign)}</th>"
        f"<th class='group sep' colspan='4'>{html.escape(baseline)} (faded: past the matched attempts)</th>"
        "<th class='sep'></th></tr>",
        "<tr><th>#</th><th>kernel</th><th>dwarf</th><th>status</th><th>attempts</th><th>first ok</th>"
        "<th class='num'>best L ms</th><th class='num'>report ms [CI]</th><th class='sep'>attempts</th>"
        "<th>first ok</th><th class='num'>best L ms (same attempts)</th><th class='num'>report ms [CI]</th>"
        "<th class='num sep'>best L, baseline / this</th></tr>",
        "</thead><tbody>",
    ]
    for r in rows:
        k = r["kernel"]
        mine, theirs = run.get(k, []), base.get(k, [])
        n = len(mine)
        mb, mms = best_of(mine)
        _, tms = best_of(theirs[:n]) if n else (None, None)
        b = brows.get(k) or {}
        ratio = f"{tms / mms:.2f}×" if mms and tms else "–"
        cols = [
            f"<td class='num muted'>{fmt(r['position'])}</td>",
            f"<td>{html.escape(k)}</td>",
            f"<td class='muted'>{html.escape((r['dwarf'] or '').replace('_', ' '))}</td>",
            f"<td>{status(r)}</td>",
            f"<td>{strip([i['outcome'] for i in mine], iterations, mb)}</td>",
            f"<td class='num'>{fmt(first_ok(mine))}</td>",
            f"<td class='num'>{fmt(mms)}</td>",
            f"<td class='num'>{interval(r['report_median_ms'], r['report_ci_low_ms'], r['report_ci_high_ms'])}</td>",
        ]
        if theirs:
            cols += [
                f"<td class='sep'>{strip([i['outcome'] for i in theirs], iterations, b.get('best_iteration'), n)}</td>",
                f"<td class='num'>{fmt(first_ok(theirs))}</td>",
                f"<td class='num'>{fmt(tms)}</td>",
                f"<td class='num'>{interval(b.get('report_median_ms'), b.get('report_ci_low_ms'), b.get('report_ci_high_ms'))}</td>",
            ]
        else:
            cols += ["<td class='sep muted' colspan='4'>not in the baseline</td>"]
        cols.append(f"<td class='num sep'>{ratio}</td>")
        lines.append("<tr>" + "".join(cols) + "</tr>")
    lines.append("</tbody></table>")
    legend = "".join(
        f"<span><span class='cell' style='background:{c}'></span> {html.escape(label)}</span>"
        for c, label in dict(OUTCOME_STYLE.values()).items()
    )
    lines.append(
        f"<p class='legend muted'>{legend}<span><span class='cell empty'></span> not run yet</span>"
        "<span><span class='cell best' style='background:#1b7f3b'></span> best attempt</span></p>"
        "<p class='muted'>first ok: the first attempt that validated. best L ms: the lowest attempt median (10 runs, "
        "descriptive). report: a fresh job's median of 20 timed runs (CUDA events) with its 95.9 % interval. "
        "best L, baseline / this: above 1 means this campaign is faster at the same attempts.</p>"
    )
    return "\n".join(lines)


class Watch:
    """Reads the database at most every ``refresh`` seconds and renders the page."""

    def __init__(self, url: str, schema: str, campaign: str, baseline: str, refresh: int) -> None:
        self.url, self.schema, self.campaign, self.baseline, self.refresh = url, schema, campaign, baseline, refresh
        self.lock = threading.Lock()
        self.page, self.made = "", 0.0

    def fetch(self, cur: psycopg.Cursor[Any], campaign: str) -> list[dict[str, Any]]:
        cur.execute(ROWS.format(s=self.schema), (campaign,))
        cols = [d.name for d in cur.description or ()]
        # Postgres sums come back as Decimal: plain floats for arithmetic and formatting.
        return [
            {c: float(v) if isinstance(v, decimal.Decimal) else v for c, v in zip(cols, row, strict=True)}
            for row in cur.fetchall()
        ]

    def iterations(self, cur: psycopg.Cursor[Any], campaign: str) -> dict[str, list[dict[str, Any]]]:
        cur.execute(ITERS.format(s=self.schema), (NUMA, campaign))
        cols = [d.name for d in cur.description or ()]
        out: dict[str, list[dict[str, Any]]] = {}
        for row in cur.fetchall():
            it = dict(zip(cols, row, strict=True))
            out.setdefault(it["kernel"], []).append(it)
        for its in out.values():
            its.sort(key=lambda i: i["iteration"])
        return out

    def render(self) -> str:
        now = datetime.datetime.now().strftime("%H:%M:%S")
        title = f"API campaign {self.campaign}"
        try:
            with psycopg.connect(self.url, connect_timeout=15) as conn, conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(SETTINGS.format(s=self.schema), (self.campaign,))
                settings = cur.fetchone()
                rows = sorted(
                    self.fetch(cur, self.campaign),
                    key=lambda r: (r["position"] is None, r["position"] or 0, r["kernel"]),
                )
                brows = {r["kernel"]: r for r in self.fetch(cur, self.baseline)}
                run, base = self.iterations(cur, self.campaign), self.iterations(cur, self.baseline)
        except psycopg.Error as e:
            body = f"<p class='err'>database: {html.escape(campaign_db.scrub(str(e)).strip())}</p>"
            return PAGE.format(refresh=self.refresh, title=title, subtitle=f"updated {now}", body=body)
        if settings is None:
            body = "<p>This campaign is not in the database yet.</p>"
            return PAGE.format(refresh=self.refresh, title=title, subtitle=f"updated {now}", body=body)
        iterations, version, created = settings
        subtitle = (
            f"version {html.escape(version or '–')} · {iterations} attempts per kernel · started "
            f"{created.astimezone():%Y-%m-%d %H:%M} · updated {now}, every {self.refresh} s"
            + f" · baseline {html.escape(self.baseline)}"
        )
        body = summary(run, base, rows, brows, self.campaign, self.baseline) + table(
            rows, run, base, brows, iterations, self.campaign, self.baseline
        )
        return PAGE.format(refresh=self.refresh, title=title, subtitle=subtitle, body=body)

    def current(self) -> str:
        with self.lock:
            if time.monotonic() - self.made >= self.refresh or not self.page:
                self.page, self.made = self.render(), time.monotonic()
            return self.page


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--campaign", required=True)
    p.add_argument("--baseline", default="ds-low-full", help="the campaign to compare with (default ds-low-full)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--refresh", type=int, default=60, help="seconds between reloads and database reads")
    args = p.parse_args()
    url = campaign_db.database_url()
    if not url:
        raise SystemExit(f"no database: put {campaign_db.URL_VAR}=... in keys.env")
    watch = Watch(
        url, os.environ.get(campaign_db.SCHEMA_VAR) or "campaign", args.campaign, args.baseline, max(10, args.refresh)
    )

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            data = watch.current().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - http.server's name
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"watching {args.campaign} on http://127.0.0.1:{args.port} (Ctrl-C to stop)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
