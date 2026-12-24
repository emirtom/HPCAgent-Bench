# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The API campaign's shared PostgreSQL database (Neon or any Postgres): every result for analysis by SQL, and the
work queue that lets several people run one campaign from their own machines.

The campaign folder stays the record that a run resumes from. Everything uploaded is a pure function of that folder
(:func:`rows_of`), written with idempotent upserts on natural keys, so an upload can be repeated at any time: after
each iteration, at the end of a kernel, or later with ``api_campaign.py db-sync`` (also how older campaigns are
backfilled). A database error never stops a run: it is noted and the next upload catches up. Claims are the one thing
the database decides: a worker runs a kernel only after claiming it, so two people never run the same kernel.

The connection string comes from ``CAMPAIGN_DATABASE_URL``, exported or in ``keys.env`` (git-ignored, mode 600); it
is never passed on a command line, written to a log or recorded in campaign.json. Tables live in the schema
``CAMPAIGN_DB_SCHEMA`` (default ``campaign``). Prompt texts and the models' reasoning are stored only with
``--db-texts`` (the prompts quote the NumPy references, which carry canary lines, and reasoning is most of the
volume); without it a call row keeps the reply and the prompt's hashes. A kernel a runner gave back
(``release``) starts again from its first iteration on the next machine: the commits an iteration was measured at
live in the first runner's repository.

Tables (one row per): ``campaigns`` (settings, with the run's version tag), ``kernels`` (queue status
``pending`` -> ``running`` -> ``done``, heartbeat, and the kernel's summary), ``iterations``,
``calls`` (LLM calls, with the reply), ``launches`` (each GPU kernel launch ncu profiled), ``measurements`` (the
re-measurements at the report size, with their timed runs and the median's confidence interval), ``prompt_texts``. Views: ``kernel_results``, ``iteration_results``.
"""

import contextlib
import getpass
import hashlib
import json
import os
import pathlib
import re
import socket
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import api_loop
import llm_api

URL_VAR = "CAMPAIGN_DATABASE_URL"
SCHEMA_VAR = "CAMPAIGN_DB_SCHEMA"
RUNNER_VAR = "CAMPAIGN_RUNNER"
#: A kernel ``running`` (or ``infra_error``) with no upload for this long is free to take: its runner stopped.
#: Every iteration uploads (and so beats), and one iteration takes minutes, so a live run never comes close.
STALE_HOURS = 3
#: After a failed upload, uploads are skipped this long (the next one sends everything the folder holds).
BACKOFF_S = 300.0
TASK_HEADING = "## Your task"

TABLES = """
CREATE TABLE IF NOT EXISTS {s}.campaigns (
    campaign text PRIMARY KEY,
    model text, provider text, temperature double precision, max_tokens integer, reasoning_effort text,
    iterations integer, minutes integer, steps text[], target text, report text, base text,
    prompt_hash text, tools_sha text, created timestamptz, settings jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS {s}.kernels (
    campaign text NOT NULL, kernel text NOT NULL, dwarf text, position integer,
    status text NOT NULL DEFAULT 'pending',
    runner text, host text, claimed_at timestamptz, finished_at timestamptz,
    had_ours boolean, best_iteration integer, best_sha text, iter1_ms double precision, best_ms double precision,
    summary jsonb,
    PRIMARY KEY (campaign, kernel)
);
CREATE TABLE IF NOT EXISTS {s}.iterations (
    campaign text NOT NULL, kernel text NOT NULL, iteration integer NOT NULL,
    outcome text, recorded_outcome text, sha text, dtype text,
    s_ms double precision, target text, target_ms double precision, bound text, roof_pct double precision,
    hypothesis text, code text, error text, roofline text, digest text,
    gpu_seconds double precision, wall_seconds double precision,
    llm_s double precision, commit_s double precision, sync_s double precision, static_tests_s double precision,
    gpu_queue_s double precision, gpu_job_s double precision, roofline_s double precision,
    step_seconds jsonb, roofline_cells jsonb,
    ncu_kernel_ms double precision, dram_read_mb double precision, dram_write_mb double precision,
    l2_mb double precision, gflop double precision, launch_count integer, ncu_params jsonb,
    host text, gpu text, torch text, cuda text, triton text,
    runner text, tools_sha text, started timestamptz, finished timestamptz,
    raw jsonb NOT NULL,
    PRIMARY KEY (campaign, kernel, iteration)
);
CREATE TABLE IF NOT EXISTS {s}.calls (
    campaign text NOT NULL, kernel text NOT NULL, iteration integer NOT NULL, attempt integer NOT NULL,
    prompt_tokens integer, completion_tokens integer, reasoning_tokens integer, cached_tokens integer,
    seconds double precision, finish_reason text, reply_chars integer, reasoning_chars integer, resumed boolean,
    served_model text, sampling jsonb, system_hash text, shared_hash text, rest_hash text, reply text, reasoning text,
    PRIMARY KEY (campaign, kernel, iteration, attempt)
);
CREATE TABLE IF NOT EXISTS {s}.launches (
    campaign text NOT NULL, kernel text NOT NULL, iteration integer NOT NULL, idx integer NOT NULL,
    name text, time_ms double precision, read_mb double precision, write_mb double precision,
    l2_mb double precision, gflop double precision, dram_pct double precision, sm_pct double precision,
    regs double precision, warps_active_pct double precision,
    PRIMARY KEY (campaign, kernel, iteration, idx)
);
CREATE TABLE IF NOT EXISTS {s}.measurements (
    campaign text NOT NULL, kernel text NOT NULL, label text NOT NULL,
    sha text, size text, canon_run text, outcome text, ms double precision, gpu_seconds double precision,
    error text, source text, raw jsonb,
    PRIMARY KEY (campaign, kernel, label)
);
CREATE TABLE IF NOT EXISTS {s}.prompt_texts (hash text PRIMARY KEY, text text NOT NULL);
"""
#: Columns added after the first tables were made (``CREATE TABLE IF NOT EXISTS`` leaves an old table as it is).
MIGRATIONS = """
ALTER TABLE {s}.campaigns ADD COLUMN IF NOT EXISTS version text;
ALTER TABLE {s}.kernels ADD COLUMN IF NOT EXISTS version text;
ALTER TABLE {s}.kernels ADD COLUMN IF NOT EXISTS heartbeat_at timestamptz;
ALTER TABLE {s}.iterations ADD COLUMN IF NOT EXISTS version text;
UPDATE {s}.kernels SET status = 'running' WHERE status = 'claimed';
ALTER TABLE {s}.kernels ADD COLUMN IF NOT EXISTS comparison jsonb;
ALTER TABLE {s}.iterations ADD COLUMN IF NOT EXISTS driver text;
ALTER TABLE {s}.iterations ADD COLUMN IF NOT EXISTS gpu_state jsonb;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS timer text;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS n_reps integer;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS reps_ms jsonb;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS median_ms double precision;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS ci_low_ms double precision;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS ci_high_ms double precision;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS ci_level double precision;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS host text;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS driver text;
ALTER TABLE {s}.measurements ADD COLUMN IF NOT EXISTS gpu_state jsonb;
"""

VIEWS = """
CREATE OR REPLACE VIEW {s}.iteration_results AS
SELECT i.campaign, i.version, i.kernel, k.dwarf, i.iteration, i.outcome, i.recorded_outcome, i.s_ms, i.target, i.target_ms, i.bound, i.roof_pct,
       i.hypothesis, i.gpu_seconds, i.wall_seconds, i.llm_s, i.sync_s, i.static_tests_s, i.gpu_queue_s, i.gpu_job_s,
       i.ncu_kernel_ms, i.dram_read_mb, i.dram_write_mb, i.l2_mb, i.gflop, i.launch_count,
       c.calls, c.prompt_tokens, c.completion_tokens, c.reasoning_tokens, c.cached_tokens, c.truncated,
       i.runner, i.host, i.sha, i.driver, i.gpu_state
FROM {s}.iterations i
LEFT JOIN {s}.kernels k USING (campaign, kernel)
LEFT JOIN (
    SELECT campaign, kernel, iteration, count(*) AS calls, sum(prompt_tokens) AS prompt_tokens,
           sum(completion_tokens) AS completion_tokens, sum(reasoning_tokens) AS reasoning_tokens,
           sum(cached_tokens) AS cached_tokens, count(*) FILTER (WHERE finish_reason = 'length') AS truncated
    FROM {s}.calls GROUP BY campaign, kernel, iteration
) c USING (campaign, kernel, iteration);

CREATE OR REPLACE VIEW {s}.kernel_results AS
SELECT k.campaign, k.version, k.kernel, k.dwarf, k.status, k.runner, k.heartbeat_at, k.had_ours,
       it.outcomes, it.ok_count, k.best_iteration, k.iter1_ms, k.best_ms,
       k.iter1_ms / NULLIF(k.best_ms, 0) AS speedup_best_vs_iter1,
       r.size AS report_size, r.ms AS report_ms, o.ms AS reference_ms,
       CASE WHEN r.size = o.size THEN o.ms / NULLIF(r.ms, 0) END AS speedup_report_vs_reference,
       it.prompt_tokens, it.completion_tokens, it.reasoning_tokens, it.cached_tokens, it.llm_seconds,
       it.gpu_seconds, it.wall_seconds,
       r.median_ms AS report_median_ms, r.ci_low_ms AS report_ci_low_ms, r.ci_high_ms AS report_ci_high_ms,
       r.n_reps AS report_reps, o.median_ms AS reference_median_ms, o.ci_low_ms AS reference_ci_low_ms,
       o.ci_high_ms AS reference_ci_high_ms, k.comparison->>'verdict' AS llm_vs_ours,
       (k.comparison->>'speedup')::double precision AS speedup_llm_vs_ours,
       (k.comparison->>'speedup_low')::double precision AS speedup_low,
       (k.comparison->>'speedup_high')::double precision AS speedup_high,
       (k.comparison->>'mann_whitney_p')::double precision AS mann_whitney_p,
       r.host AS report_host, r.driver AS report_driver
FROM {s}.kernels k
LEFT JOIN (
    SELECT campaign, kernel, array_agg(outcome ORDER BY iteration) AS outcomes,
           count(*) FILTER (WHERE outcome = 'ok') AS ok_count,
           sum(prompt_tokens) AS prompt_tokens, sum(completion_tokens) AS completion_tokens,
           sum(reasoning_tokens) AS reasoning_tokens, sum(cached_tokens) AS cached_tokens,
           sum(llm_s) AS llm_seconds, sum(gpu_seconds) AS gpu_seconds, sum(wall_seconds) AS wall_seconds
    FROM {s}.iteration_results GROUP BY campaign, kernel
) it USING (campaign, kernel)
LEFT JOIN {s}.measurements r ON r.campaign = k.campaign AND r.kernel = k.kernel AND r.label = 'report'
LEFT JOIN {s}.measurements o ON o.campaign = k.campaign AND o.kernel = k.kernel AND o.label = 'reference';
"""

KEYS = {
    "campaigns": ("campaign",),
    "kernels": ("campaign", "kernel"),
    "iterations": ("campaign", "kernel", "iteration"),
    "calls": ("campaign", "kernel", "iteration", "attempt"),
    "launches": ("campaign", "kernel", "iteration", "idx"),
    "measurements": ("campaign", "kernel", "label"),
    "prompt_texts": ("hash",),
}
JSON_COLUMNS = {
    "settings",
    "summary",
    "step_seconds",
    "roofline_cells",
    "ncu_params",
    "raw",
    "sampling",
    "comparison",
    "gpu_state",
    "reps_ms",
}
#: Settings two runners of one campaign must share (beside the base and the prompt hash).
SHARED_SETTINGS = (
    "model",
    "provider",
    "temperature",
    "max_tokens",
    "reasoning_effort",
    "iterations",
    "minutes",
    "steps",
    "target",
    "report",
    "base",
    "prompt_hash",
    "version",
    "independent",
    "no_profile",
    "no_knowledge",
    "errors_only",
)

HOST_LINE = re.compile(r"^host: (\S+)\s+gpu: ([^,]+)", re.M)
VERSIONS_LINE = re.compile(r"^torch (\S+) cuda (\S+) triton (\S+)", re.M)
SECRET = re.compile(r"postgres(?:ql)?://\S+|\S+\.neon\.tech\S*|password=\S+", re.I)


class DatabaseError(Exception):
    """The database could not be reached or refused a statement (the message never holds the connection string)."""


def scrub(text: str) -> str:
    """``text`` without anything that looks like a connection string or a database host."""
    return SECRET.sub("<database>", text)


def database_url(environ: Mapping[str, str] | None = None) -> str | None:
    """The connection string from the environment or keys.env, or None."""
    return llm_api.with_keys(os.environ if environ is None else environ).get(URL_VAR) or None


def runner_label(environ: Mapping[str, str] | None = None) -> str:
    """Who runs the campaign, recorded with every row and owning its claims: ``CAMPAIGN_RUNNER`` (exported or in
    keys.env), else the login name."""
    env = llm_api.with_keys(os.environ if environ is None else environ)
    return env.get(RUNNER_VAR) or getpass.getuser()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def number(value: object) -> float | None:
    """A float from a number or a string such as ``92%``; None otherwise."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        hit = re.search(r"-?\d+(?:\.\d+)?", value)
        return float(hit.group()) if hit else None
    return None


def read_json(path: pathlib.Path) -> Any:  # noqa: ANN401 - whatever the file holds
    return json.loads(path.read_text()) if path.exists() else None


# -- rows from a campaign folder (pure: no database) -------------------------------------------------------------


def iteration_paths(kdir: pathlib.Path) -> list[pathlib.Path]:
    return sorted(kdir.glob("iter*/result.json"), key=lambda p: int(p.parent.name.removeprefix("iter")))


def logged_calls(kdir: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    """llm_api's log (``calls.jsonl``) by tag, in order."""
    by_tag: dict[str, list[dict[str, Any]]] = {}
    path = kdir / "calls.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                by_tag.setdefault(str(entry.get("tag", "")), []).append(entry)
    return by_tag


def prompt_parts(messages: Sequence[Mapping[str, Any]]) -> tuple[str, str, str]:
    """``(system, shared, rest)``: the system message; the user message up to the task (the part every kernel
    shares); and the task, the kernel's files, the analysis and any retry turns."""
    system = str(messages[0].get("content", "")) if messages else ""
    user = str(messages[1].get("content", "")) if len(messages) > 1 else ""
    cut = user.find(TASK_HEADING)
    shared = user[:cut] if cut > 0 else ""
    rest = user[len(shared) :]
    if len(messages) > 2:
        rest += "\n\n" + json.dumps(list(messages[2:]))
    return system, shared, rest


def classify_again(r: Mapping[str, Any], out: str, target: str) -> str:
    """The outcome the current classifier gives a saved GPU job (an older run may have recorded another)."""
    if r.get("outcome") in ("no_code", "static_failed") or not out:
        return str(r.get("outcome"))
    try:
        return api_loop.classify(out, api_loop.results_of(out), target)[0]
    except api_loop.InfraError:
        return str(r.get("outcome"))


def rows_of(
    kdir: pathlib.Path, settings: Mapping[str, Any], *, runner: str, dwarf: str = "", texts: bool = False
) -> dict[str, list[dict[str, Any]]]:
    """Every row one kernel's folder holds, by table: what an upload sends. Repeating it changes nothing."""
    campaign, kernel = str(settings["campaign"]), kdir.name
    target = str(settings.get("target", api_loop.TARGET))
    rows: dict[str, list[dict[str, Any]]] = {t: [] for t in KEYS if t != "campaigns"}
    logged = logged_calls(kdir)
    for path in iteration_paths(kdir):
        r = json.loads(path.read_text())
        it, i = path.parent, int(r["iteration"])
        out = (it / "gpu.out").read_text() if (it / "gpu.out").exists() else ""
        host, versions, facts = HOST_LINE.search(out), VERSIONS_LINE.search(out), api_loop.job_facts(out)
        tm, cells = r.get("timings") or {}, r.get("roofline_cells") or {}
        ncu = r.get("ncu") or api_loop.ncu_summary(r.get("results") or []) or {}  # older records lack the summary
        flops = ncu.get("flops") or {}
        rows["iterations"].append(
            {
                "campaign": campaign,
                "kernel": kernel,
                "iteration": i,
                "version": settings.get("version"),
                "outcome": classify_again(r, out, target),
                "recorded_outcome": r.get("outcome"),
                "sha": r.get("sha") or None,
                "dtype": r.get("dtype"),
                "s_ms": number((r.get("medians") or {}).get("S")),
                "target": target,
                "target_ms": number((r.get("medians") or {}).get(target)),
                "bound": r.get("bound"),
                "roof_pct": number(r.get("roof_pct")),
                "hypothesis": r.get("hypothesis"),
                "code": r.get("code"),
                "error": r.get("error"),
                "roofline": r.get("roofline"),
                "digest": r.get("digest"),
                "gpu_seconds": number(r.get("gpu_seconds")),
                "wall_seconds": number(r.get("wall_seconds")),
                **{f"{p}_s": number(tm.get(p)) for p in api_loop.PHASES},
                # Records older than the per-phase timings: the calls' own durations.
                "llm_s": number(tm["llm"]) if "llm" in tm else sum(c.get("seconds") or 0 for c in r.get("calls") or []),
                "step_seconds": r.get("step_seconds"),
                "roofline_cells": cells or None,
                "ncu_kernel_ms": number(ncu.get("kernel_time_ms")),
                "dram_read_mb": number(ncu.get("dram_read_MB")),
                "dram_write_mb": number(ncu.get("dram_write_MB")),
                "l2_mb": number(ncu.get("l2_MB")),
                "gflop": sum(flops.values()) / 1e9 if flops else None,
                "launch_count": ncu.get("launch_count"),
                "ncu_params": ncu.get("params"),
                "host": host.group(1) if host else None,
                "gpu": host.group(2).strip() if host else None,
                "torch": versions.group(1) if versions else None,
                "cuda": versions.group(2) if versions else None,
                "triton": versions.group(3) if versions else None,
                "driver": facts.get("driver"),
                "gpu_state": facts.get("gpu_state"),
                "runner": r.get("runner") or runner,
                "tools_sha": r.get("tools_sha") or settings.get("tools_sha"),
                "started": r.get("started"),
                "finished": r.get("finished"),
                "raw": r,
            }
        )
        full = next((x for x in r.get("results") or [] if x.get("kind") == "ncu"), None)
        for n, launch in enumerate((full or {}).get("launches") or []):
            lf = launch.get("flops") or {}
            rows["launches"].append(
                {
                    "campaign": campaign,
                    "kernel": kernel,
                    "iteration": i,
                    "idx": n,
                    "name": launch.get("name"),
                    "time_ms": number(launch.get("time_ms")),
                    "read_mb": number(launch.get("read_MB")),
                    "write_mb": number(launch.get("write_MB")),
                    "l2_mb": number(launch.get("l2_MB")),
                    "gflop": sum(lf.values()) / 1e9 if lf else None,
                    "dram_pct": number(launch.get("dram_pct")),
                    "sm_pct": number(launch.get("sm_pct")),
                    "regs": number(launch.get("regs")),
                    "warps_active_pct": number(launch.get("warps_active_pct")),
                }
            )
        for attempt, call in enumerate(r.get("calls") or []):
            tag = f"{kernel} iter{i}" + (" retry" if attempt else "")
            saved = read_json(it / f"call{attempt}.json") or {}
            reply_file = it / ("reply.md" if attempt == 0 else "reply-retry.md")
            reply = saved.get("text") or (reply_file.read_text() if reply_file.exists() else None)
            entries = logged.get(tag, [])
            entry = next((e for e in entries if reply is not None and e.get("text") == reply), None)
            entry = entry or (entries[-1] if entries else {})
            system, shared, rest = prompt_parts(entry.get("messages") or [])
            hashes = {
                name: text_hash(t) if t else None
                for name, t in (("system", system), ("shared", shared), ("rest", rest))
            }
            if texts:
                rows["prompt_texts"] += [
                    {"hash": hashes[name], "text": t}
                    for name, t in (("system", system), ("shared", shared), ("rest", rest))
                    if t
                ]
            rows["calls"].append(
                {
                    "campaign": campaign,
                    "kernel": kernel,
                    "iteration": i,
                    "attempt": attempt,
                    **{
                        k: call.get(k)
                        for k in (
                            "prompt_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                            "cached_tokens",
                            "seconds",
                            "finish_reason",
                            "reply_chars",
                            "reasoning_chars",
                        )
                    },
                    "resumed": bool(call.get("resumed")),
                    "served_model": entry.get("served_model"),
                    "sampling": entry.get("sampling"),
                    "system_hash": hashes["system"],
                    "shared_hash": hashes["shared"],
                    "rest_hash": hashes["rest"],
                    "reply": reply,
                    "reasoning": entry.get("reasoning") if texts else None,
                }
            )
    summary = read_json(kdir / "summary.json")
    measured: dict[str, dict[str, Any]] = {}
    for label in ("report", "reference"):
        m = read_json(kdir / f"{label}.json") or (summary or {}).get(label)
        out_path = kdir / f"{label}.gpu.out"
        if m and out_path.exists():  # the timed runs and job facts, also for a measurement saved before they were kept
            m = {**api_loop.report_samples(out_path.read_text()), **m}
        if m:
            measured[label] = m
            rows["measurements"].append(
                {
                    "campaign": campaign,
                    "kernel": kernel,
                    "label": label,
                    "sha": m.get("sha"),
                    "size": m.get("size"),
                    "canon_run": m.get("canon_run"),
                    "outcome": m.get("outcome"),
                    "ms": number(m.get("ms")),
                    "gpu_seconds": number(m.get("gpu_seconds")),
                    "error": m.get("error") or None,
                    "source": "campaign",
                    "timer": m.get("timer"),
                    "n_reps": m.get("n"),
                    "reps_ms": m.get("reps_ms"),
                    "median_ms": number(m.get("median_ms")),
                    "ci_low_ms": number(m.get("ci_low_ms")),
                    "ci_high_ms": number(m.get("ci_high_ms")),
                    "ci_level": number(m.get("ci_level")),
                    "host": m.get("host"),
                    "driver": m.get("driver"),
                    "gpu_state": m.get("gpu_state"),
                    "raw": m,
                }
            )
    state = read_json(kdir / "state.json") or {}
    status = "done" if summary else "infra_error" if state.get("status") == "infra_error" else "running"
    rows["kernels"].append(
        {
            "campaign": campaign,
            "kernel": kernel,
            "version": settings.get("version"),
            "dwarf": (summary or {}).get("dwarf") or dwarf or None,
            "status": status,
            "runner": runner,
            "had_ours": (summary or {}).get("had_ours"),
            "best_iteration": (summary or {}).get("best_iteration"),
            "best_sha": (summary or {}).get("best_sha"),
            "iter1_ms": number((summary or {}).get("iter1_ms")),
            "best_ms": number((summary or {}).get("best_ms")),
            "comparison": api_loop.compare(measured.get("report"), measured.get("reference")),
            "summary": summary,
        }
    )
    return rows


def campaign_row(settings: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "campaign": settings["campaign"],
        **{
            k: settings.get(k)
            for k in (
                "model",
                "provider",
                "temperature",
                "max_tokens",
                "reasoning_effort",
                "iterations",
                "minutes",
                "steps",
                "target",
                "report",
                "base",
                "prompt_hash",
                "tools_sha",
                "created",
                "version",
            )
        },
        "settings": dict(settings),
    }


# -- the database ---------------------------------------------------------------------------------------------------


class Database:
    """One campaign database; every method opens a short connection (Neon's endpoint sleeps between uses)."""

    def __init__(
        self,
        url: str,
        *,
        schema: str | None = None,
        runner: str | None = None,
        texts: bool = False,
        note: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.url = url
        self.schema = schema or os.environ.get(SCHEMA_VAR) or "campaign"
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", self.schema):
            raise DatabaseError(f"schema name {self.schema!r}: use lowercase letters, digits and underscores")
        self.runner = runner or runner_label()
        self.host = socket.gethostname()
        self.texts = texts
        self.note = note
        self.ready = False
        self.failed_at = 0.0

    @contextlib.contextmanager
    def connect(self) -> Iterator[Any]:
        """A connection in one transaction, committed on success; errors become DatabaseError, scrubbed."""
        try:
            import psycopg  # noqa: PLC0415 - only runs that use the database need the driver
        except ImportError as e:
            raise DatabaseError("psycopg is missing: run api_campaign.py with `uv run` (it declares the driver)") from e
        try:
            # No prepared statements: Neon's pooled endpoint (PgBouncer) does not keep them between transactions.
            with psycopg.connect(self.url, connect_timeout=15, prepare_threshold=None) as conn:
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL statement_timeout = '60s'")
                    if not self.ready:  # one runner at a time makes the tables (concurrent DDL can collide)
                        cur.execute("SELECT pg_advisory_xact_lock(hashtext('campaign_db schema'))")
                        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
                        cur.execute(TABLES.format(s=self.schema))
                        cur.execute(MIGRATIONS.format(s=self.schema))
                        try:
                            with conn.transaction():  # a savepoint: a view whose columns changed is made anew
                                cur.execute(VIEWS.format(s=self.schema))
                        except psycopg.errors.InvalidTableDefinition:
                            cur.execute(
                                f"DROP VIEW IF EXISTS {self.schema}.kernel_results, {self.schema}.iteration_results"
                            )
                            cur.execute(VIEWS.format(s=self.schema))
                yield conn
                conn.commit()
                self.ready = True
        except psycopg.Error as e:
            raise DatabaseError(scrub(f"{type(e).__name__}: {e}".strip())) from None

    def upsert(self, cur: Any, table: str, rows: Sequence[Mapping[str, Any]]) -> None:  # noqa: ANN401
        if not rows:
            return
        from psycopg.types.json import Jsonb  # noqa: PLC0415

        keys = KEYS[table]
        columns = list(rows[0])
        update = [c for c in columns if c not in keys]
        sql = (
            f"INSERT INTO {self.schema}.{table} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) "
            f"ON CONFLICT ({', '.join(keys)}) DO "
            + (f"UPDATE SET {', '.join(f'{c} = EXCLUDED.{c}' for c in update)}" if update else "NOTHING")
        )
        cur.executemany(
            sql,
            [[Jsonb(row[c]) if c in JSON_COLUMNS and row[c] is not None else row[c] for c in columns] for row in rows],
        )

    # -- campaign and queue ----------------------------------------------------------------------------------------

    def recorded(self, campaign: str) -> tuple[dict[str, Any] | None, list[tuple[str, str]]]:
        """The campaign's recorded settings (None if new) and its kernels as (dwarf, name), in queue order."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT settings FROM {self.schema}.campaigns WHERE campaign = %s", (campaign,))
            hit = cur.fetchone()
            cur.execute(
                f"SELECT coalesce(dwarf, ''), kernel FROM {self.schema}.kernels WHERE campaign = %s "
                f"ORDER BY position NULLS LAST, kernel",
                (campaign,),
            )
            return (dict(hit[0]) if hit else None), [(str(d), str(k)) for d, k in cur.fetchall()]

    def join(self, settings: Mapping[str, Any], kernels: Sequence[tuple[str, str]]) -> dict[str, Any]:
        """Record the campaign and its kernels (dwarf, name) if new, else check this run shares its settings; returns
        the recorded settings. Raises DatabaseError on a mismatch."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT settings FROM {self.schema}.campaigns WHERE campaign = %s", (settings["campaign"],))
            hit = cur.fetchone()
            if hit:
                known = dict(hit[0])
                diff = [k for k in SHARED_SETTINGS if known.get(k) != settings.get(k)]
                if diff:
                    shown = ", ".join(f"{k}: {known.get(k)!r} there, {settings.get(k)!r} here" for k in diff)
                    raise DatabaseError(f"campaign {settings['campaign']} in the database has other settings ({shown})")
            else:
                self.upsert(cur, "campaigns", [campaign_row(settings)])
                known = dict(settings)
            cur.execute(
                f"INSERT INTO {self.schema}.kernels (campaign, kernel, version, dwarf, position) "
                f"SELECT %s, k, %s, d, p FROM unnest(%s::text[], %s::text[]) WITH ORDINALITY AS t(k, d, p) "
                f"ON CONFLICT (campaign, kernel) DO NOTHING",
                (settings["campaign"], settings.get("version"), [k for _, k in kernels], [d for d, _ in kernels]),
            )
            return known

    def claim(self, campaign: str, busy: Sequence[str] = (), own_only: bool = False) -> str | None:
        """Mark the next kernel nobody runs as ``running`` by this runner and return it; None when nothing is left.
        First this runner's own unfinished kernels (a resumed run), then in queue order the pending ones and those
        whose runner stopped: ``running`` or ``infra_error`` with no heartbeat for STALE_HOURS (a dead laptop; the
        kernel restarts from iteration 1). Atomic, so two runners never get the same kernel. ``busy`` are kernels
        this process runs already. ``own_only`` (a run finishing up) takes only this runner's unfinished kernels."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE {self.schema}.kernels SET status = 'running', runner = %(runner)s, host = %(host)s,
                       claimed_at = now(), heartbeat_at = now()
                WHERE (campaign, kernel) = (
                    SELECT campaign, kernel FROM {self.schema}.kernels
                    WHERE campaign = %(campaign)s AND NOT (kernel = ANY(%(busy)s::text[]))
                      AND (NOT %(own_only)s OR (status IN ('running', 'infra_error') AND runner = %(runner)s))
                      AND (status = 'pending'
                           OR (status IN ('running', 'infra_error')
                               AND (runner = %(runner)s
                                    OR coalesce(heartbeat_at, claimed_at) < now() - make_interval(hours => %(stale)s))))
                    ORDER BY (status <> 'pending' AND runner = %(runner)s) DESC, position
                    LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                RETURNING kernel
                """,
                {
                    "runner": self.runner,
                    "host": self.host,
                    "campaign": campaign,
                    "busy": list(busy),
                    "stale": STALE_HOURS,
                    "own_only": own_only,
                },
            )
            hit = cur.fetchone()
            return str(hit[0]) if hit else None

    def release(self, campaign: str) -> list[str]:
        """Give this runner's unfinished kernels back to the queue, so others can take them."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE {self.schema}.kernels SET status = 'pending', runner = NULL, host = NULL, claimed_at = NULL "
                f"WHERE campaign = %s AND runner = %s AND status IN ('running', 'infra_error') RETURNING kernel",
                (campaign, self.runner),
            )
            return sorted(str(r[0]) for r in cur.fetchall())

    def progress(self, campaign: str) -> dict[str, int]:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT status, count(*) FROM {self.schema}.kernels WHERE campaign = %s GROUP BY status", (campaign,)
            )
            return {str(s): int(n) for s, n in cur.fetchall()}

    # -- results -------------------------------------------------------------------------------------------------

    def upload(
        self, kdir: pathlib.Path, settings: Mapping[str, Any], dwarf: str = "", *, backfill: bool = False
    ) -> bool:
        """Everything one kernel's folder holds, if the kernel is this runner's: claimed by it, or not in the
        database yet; with ``backfill`` (db-sync) also a kernel nobody holds, without claiming it. A kernel another
        runner holds or finished is left alone, so a stale folder never takes a kernel back. The kernel's rows are
        replaced, not merged, so a restarted kernel leaves no rows of the earlier attempt. Returns whether it wrote.
        Raises DatabaseError."""
        rows = rows_of(kdir, settings, runner=self.runner, dwarf=dwarf, texts=self.texts)
        (kernel,) = rows.pop("kernels")
        key = (kernel["campaign"], kernel["kernel"])
        with self.connect() as conn, conn.cursor() as cur:
            from psycopg.types.json import Jsonb  # noqa: PLC0415

            cur.execute(
                f"SELECT status, runner FROM {self.schema}.kernels WHERE campaign = %s AND kernel = %s FOR UPDATE", key
            )
            hit = cur.fetchone()
            status, runner = hit if hit else (None, None)
            if status == "done" and kernel["status"] != "done":
                return False  # never undo a finished kernel from an older copy of its folder
            mine = hit is None or runner == self.runner
            if not (mine or (backfill and runner is None)):
                return False
            if not mine and kernel["status"] != "done":
                kernel["status"], kernel["runner"] = "pending", None  # a backfill of a partial kernel claims nothing
            cur.execute(
                f"""
                INSERT INTO {self.schema}.kernels (campaign, kernel, version, dwarf, status, runner, host, had_ours,
                    best_iteration, best_sha, iter1_ms, best_ms, summary, comparison, finished_at, heartbeat_at)
                VALUES (%(campaign)s, %(kernel)s, %(version)s, %(dwarf)s, %(status)s, %(runner)s, %(host)s,
                    %(had_ours)s, %(best_iteration)s, %(best_sha)s, %(iter1_ms)s, %(best_ms)s, %(summary)s,
                    %(comparison)s, CASE WHEN %(status)s = 'done' THEN now() END, now())
                ON CONFLICT (campaign, kernel) DO UPDATE SET
                    dwarf = COALESCE(EXCLUDED.dwarf, kernels.dwarf), status = EXCLUDED.status,
                    runner = EXCLUDED.runner, host = EXCLUDED.host, had_ours = EXCLUDED.had_ours,
                    best_iteration = EXCLUDED.best_iteration, best_sha = EXCLUDED.best_sha,
                    iter1_ms = EXCLUDED.iter1_ms, best_ms = EXCLUDED.best_ms, summary = EXCLUDED.summary,
                    comparison = EXCLUDED.comparison, finished_at = COALESCE(kernels.finished_at, EXCLUDED.finished_at),
                    version = COALESCE(EXCLUDED.version, kernels.version), heartbeat_at = now()
                """,
                {
                    **kernel,
                    "host": self.host if kernel["runner"] else None,
                    "summary": Jsonb(kernel["summary"]) if kernel["summary"] else None,
                    "comparison": Jsonb(kernel["comparison"]) if kernel["comparison"] else None,
                },
            )
            for table in ("iterations", "calls", "launches", "measurements"):
                cur.execute(f"DELETE FROM {self.schema}.{table} WHERE campaign = %s AND kernel = %s", key)
                self.upsert(cur, table, rows[table])
            self.upsert(cur, "prompt_texts", rows["prompt_texts"])
            return True

    def upload_quietly(self, kdir: pathlib.Path, settings: Mapping[str, Any], dwarf: str = "") -> bool:
        """``upload`` that never raises: a failure is noted, and uploads pause for BACKOFF_S (the next one catches
        up, since an upload sends the whole folder)."""
        if self.failed_at and time.monotonic() - self.failed_at < BACKOFF_S:
            return False
        try:
            if not self.upload(kdir, settings, dwarf):
                self.note(f"{kdir.name}: not uploaded, the database has it running or finished by another runner")
        except Exception as e:  # noqa: BLE001 - an upload must never stop a run
            self.failed_at = time.monotonic()
            self.note(f"{kdir.name}: database upload failed, retried later ({scrub(str(e))})")
            return False
        self.failed_at = 0.0
        return True
