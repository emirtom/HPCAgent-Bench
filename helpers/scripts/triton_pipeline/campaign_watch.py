#!/usr/bin/env python3
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2"]
# ///
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A live page of one API campaign's kernels, beside a baseline campaign, read from the shared database.

    uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/campaign_watch.py \
        --campaign ds-low-v3b --baseline ds-low-full

then open http://127.0.0.1:8765 (``--port``). The page reloads itself every ``--refresh`` seconds (default 60) and
reads the database at most that often, however many tabs are open. It only reads (a read-only transaction), listens
on 127.0.0.1 only, and the connection string (``CAMPAIGN_DATABASE_URL``, exported or in keys.env) never reaches the
page. One row per kernel of the campaign, in queue order: status and runner, every iteration's outcome, the best
iteration's L median (descriptive: the best of up to ten), and the report measurement (median of 20 timed runs with
its confidence interval) with the comparison to our hand-guided file; the baseline's numbers for the same kernel
beside it. Counts and sums only: no ratio or percentage is averaged.
"""

import argparse
import contextlib
import datetime
import decimal
import html
import http.server
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# Sibling tool: this folder is on sys.path when the tools run as scripts.
import campaign_db
import psycopg

ROWS = """
SELECT r.kernel, r.dwarf, r.status, r.runner, r.heartbeat_at, r.outcomes, r.ok_count, r.best_iteration, r.best_ms,
       r.report_median_ms, r.report_ci_low_ms, r.report_ci_high_ms, r.reference_median_ms, r.llm_vs_ours,
       r.speedup_llm_vs_ours, r.speedup_low, r.speedup_high, r.gpu_seconds, r.completion_tokens, r.had_ours,
       k.position
FROM {s}.kernel_results r JOIN {s}.kernels k USING (campaign, kernel)
WHERE r.campaign = %s
"""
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
}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta http-equiv="refresh" content="{refresh}">
<title>{title}</title>
<style>
body {{ font: 14px/1.4 system-ui, sans-serif; margin: 24px; color: #1d1d1f; background: #fff; }}
@media (prefers-color-scheme: dark) {{ body {{ color: #e8e8ea; background: #161618; }}
  th {{ background: #222226 !important; }} td, th {{ border-color: #333 !important; }} .muted {{ color: #9a9aa0 !important; }} }}
h1 {{ font-size: 20px; margin: 0 0 4px; }} .muted {{ color: #6b6b70; }}
.tiles {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
.tile {{ border: 1px solid #8884; border-radius: 8px; padding: 10px 14px; min-width: 150px; }}
.tile b {{ display: block; font-size: 22px; font-variant-numeric: tabular-nums; }}
table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid #e3e3e6; padding: 5px 8px; text-align: left; white-space: nowrap; }}
th {{ position: sticky; top: 0; background: #f6f6f8; font-weight: 600; }}
td.num {{ text-align: right; }} th.group {{ text-align: center; }}
.strip {{ display: inline-flex; gap: 2px; vertical-align: middle; }}
.cell {{ width: 12px; height: 12px; border-radius: 2px; display: inline-block; }}
.empty {{ border: 1px solid #8886; width: 10px; height: 10px; }}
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


def interval(median: object, low: object, high: object) -> str:
    if median is None:
        return "–"
    return f"{fmt(median)} <span class='muted'>[{fmt(low)}–{fmt(high)}]</span>"


def verdict(row: Mapping[str, Any] | None) -> str:
    if not row or not row.get("llm_vs_ours"):
        return "–"
    words = {"llm_faster": "LLM faster", "ours_faster": "ours faster", "overlap": "overlap"}
    label = words.get(row["llm_vs_ours"], html.escape(row["llm_vs_ours"]))
    return (
        f"{label} {fmt(row['speedup_llm_vs_ours'])}× "
        f"<span class='muted'>[{fmt(row['speedup_low'])}–{fmt(row['speedup_high'])}]</span>"
    )


def strip(outcomes: Sequence[str] | None, iterations: int, best: int | None) -> str:
    cells = []
    for i in range(iterations):
        if outcomes and i < len(outcomes):
            color, label = OUTCOME_STYLE.get(outcomes[i], ("#6b6b6b", outcomes[i]))
            extra = " best" if best == i + 1 else ""
            title = f"attempt {i + 1}: {label}" + (" (best)" if extra else "")
            cells.append(f"<span class='cell{extra}' style='background:{color}' title='{html.escape(title)}'></span>")
        else:
            cells.append(f"<span class='cell empty' title='attempt {i + 1}: not run yet'></span>")
    return f"<span class='strip'>{''.join(cells)}</span>"


def status(row: Mapping[str, Any]) -> str:
    text = html.escape(row["status"] or "–")
    if row.get("runner") and row["status"] in ("running", "infra_error"):
        text += f" <span class='muted'>({html.escape(row['runner'])})</span>"
    return text


def tiles(rows: Sequence[Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]], iterations: int) -> str:
    def count(pred: Callable[[Mapping[str, Any]], bool]) -> int:
        return sum(1 for r in rows if pred(r))

    done_iters = sum(len(r["outcomes"] or []) for r in rows)
    ok_iters = sum(r["ok_count"] or 0 for r in rows)
    never = [r for r in rows if r["kernel"] in base and (base[r["kernel"]]["ok_count"] or 0) == 0]
    compared = [r for r in rows if r["llm_vs_ours"]]
    items = [
        (
            f"{count(lambda r: r['status'] == 'done')} / {len(rows)}",
            f"kernels done ({count(lambda r: r['status'] == 'running')} running, "
            f"{count(lambda r: r['status'] == 'pending')} pending)",
        ),
        (f"{done_iters} / {len(rows) * iterations}", f"iterations run ({ok_iters} ok)"),
        (
            f"{count(lambda r: (r['ok_count'] or 0) > 0)} / {len(rows)}",
            "kernels with at least one ok iteration",
        ),
    ]
    if never:
        hit = sum(1 for r in never if (r["ok_count"] or 0) > 0)
        items.append((f"{hit} / {len(never)}", "of those the baseline never validated, now validated"))
    if compared:
        items.append(
            (
                " · ".join(
                    f"{sum(1 for r in compared if r['llm_vs_ours'] == v)} {w}"
                    for v, w in (("llm_faster", "LLM"), ("ours_faster", "ours"), ("overlap", "tie"))
                ),
                f"faster by intervals, {len(compared)} compared",
            )
        )
    gpu_h = sum(r["gpu_seconds"] or 0 for r in rows) / 3600
    tokens = sum(r["completion_tokens"] or 0 for r in rows)
    items.append((f"{gpu_h:.1f} h", f"GPU time · {tokens / 1e6:.1f}M completion tokens"))
    return "<div class='tiles'>" + "".join(f"<div class='tile'><b>{a}</b>{b}</div>" for a, b in items) + "</div>"


def table(
    rows: Sequence[Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]], iterations: int, baseline: str | None
) -> str:
    head_b = f"<th class='group sep' colspan='4'>{html.escape(baseline)} (baseline)</th>" if baseline else ""
    sub_b = "<th class='sep'>attempts</th><th>ok</th><th>report ms [CI]</th><th>vs ours</th>" if baseline else ""
    lines = [
        "<table><thead>",
        f"<tr><th colspan='4'></th><th class='group' colspan='5'>this campaign</th>{head_b}</tr>",
        "<tr><th>#</th><th>kernel</th><th>dwarf</th><th>status</th><th>attempts</th><th>ok</th><th>best L ms</th>"
        f"<th>report ms [CI]</th><th>vs ours [bounds]</th>{sub_b}</tr>",
        "</thead><tbody>",
    ]
    for r in rows:
        b = base.get(r["kernel"])
        ours = r["had_ours"] if r["had_ours"] is not None else bool(b and b["had_ours"])  # known once it starts
        cols = [
            f"<td class='num muted'>{fmt(r['position'])}</td>",
            f"<td>{html.escape(r['kernel'])}{' <span class=muted>(ours)</span>' if ours else ''}</td>",
            f"<td class='muted'>{html.escape((r['dwarf'] or '').replace('_', ' '))}</td>",
            f"<td>{status(r)}</td>",
            f"<td>{strip(r['outcomes'], iterations, r['best_iteration'])}</td>",
            f"<td class='num'>{r['ok_count'] or 0}</td>",
            f"<td class='num'>{fmt(r['best_ms'])}</td>",
            f"<td class='num'>{interval(r['report_median_ms'], r['report_ci_low_ms'], r['report_ci_high_ms'])}</td>",
            f"<td>{verdict(r)}</td>",
        ]
        if baseline:
            if b:
                cols += [
                    f"<td class='sep'>{strip(b['outcomes'], iterations, b['best_iteration'])}</td>",
                    f"<td class='num'>{b['ok_count'] or 0}</td>",
                    f"<td class='num'>{interval(b['report_median_ms'], b['report_ci_low_ms'], b['report_ci_high_ms'])}</td>",
                    f"<td>{verdict(b)}</td>",
                ]
            else:
                cols += ["<td class='sep muted' colspan='4'>not in the baseline</td>"]
        lines.append("<tr>" + "".join(cols) + "</tr>")
    lines.append("</tbody></table>")
    legend = "".join(
        f"<span><span class='cell' style='background:{c}'></span> {html.escape(label)}</span>"
        for c, label in dict(OUTCOME_STYLE.values()).items()
    )
    lines.append(
        f"<p class='legend muted'>{legend}<span><span class='cell empty'></span> not run yet</span>"
        "<span><span class='cell best' style='background:#1b7f3b'></span> best attempt</span></p>"
        "<p class='muted'>best L ms: the lowest iteration median, chosen as the best of the attempts (descriptive). "
        "report: a fresh job's median of 20 timed runs (CUDA events) with its 95.9 % interval. vs ours: our median "
        "over the LLM's, verdict by non-overlapping intervals.</p>"
    )
    return "\n".join(lines)


class Watch:
    """Reads the database at most every ``refresh`` seconds and renders the page."""

    def __init__(self, url: str, schema: str, campaign: str, baseline: str | None, refresh: int) -> None:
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
                base = {r["kernel"]: r for r in self.fetch(cur, self.baseline)} if self.baseline else {}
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
            + (f" · baseline {html.escape(self.baseline)}" if self.baseline else "")
        )
        body = tiles(rows, base, iterations) + table(rows, base, iterations, self.baseline)
        return PAGE.format(refresh=self.refresh, title=title, subtitle=subtitle, body=body)

    def current(self) -> str:
        with self.lock:
            if time.monotonic() - self.made >= self.refresh or not self.page:
                self.page, self.made = self.render(), time.monotonic()
            return self.page


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--campaign", required=True)
    p.add_argument("--baseline", help="a campaign to show beside it, per kernel (for example ds-low-full)")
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
