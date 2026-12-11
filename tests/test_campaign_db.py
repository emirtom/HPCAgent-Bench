# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/triton_pipeline/campaign_db.py against a real PostgreSQL database (Neon or any other).

Skipped unless ``CAMPAIGN_DATABASE_URL`` is exported or in the tools' keys.env, and psycopg is installed::

    uv run --no-project --python 3.12 --with pytest --with 'psycopg[binary]' \\
        python -m pytest -q -p no:cacheprovider --noconftest tests/test_campaign_db.py

Each run works in its own schema ``test_<random>`` and drops it at the end.
"""

import concurrent.futures
import importlib.util
import json
import pathlib
import secrets
import sys
import types
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "helpers" / "scripts" / "triton_pipeline"


def load(name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load("llm_api")
load("api_smoke")
api_loop = load("api_loop")
campaign_db = load("campaign_db")
URL = campaign_db.database_url()
psycopg = pytest.importorskip("psycopg")
pytestmark = pytest.mark.skipif(not URL, reason=f"{campaign_db.URL_VAR} is not set")

SETTINGS = {
    "campaign": "t1",
    "model": "m/x",
    "iterations": 2,
    "target": "L",
    "report": "L",
    "base": "b" * 40,
    "prompt_hash": "p",
    "version": "v1",
    "steps": ["S", "preset:L"],
    "tools_sha": "t",
    "created": "2026-12-06T10:00:00+00:00",
}


def kernel_folder(root: pathlib.Path, name: str, *, done: bool) -> pathlib.Path:
    d = root / name
    for i, ms in ((1, 2.0), (2, 1.0)):
        record = {
            "iteration": i,
            "kernel": name,
            "outcome": "ok",
            "medians": {"S": ms / 2, "L": ms},
            "sha": f"s{i}",
            "calls": [
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "reasoning_tokens": 20,
                    "cached_tokens": 60,
                    "seconds": 3.0,
                    "finish_reason": "stop",
                }
            ],
            "roof_pct": "61%",
            "bound": "DRAM",
            "gpu_seconds": 30,
            "wall_seconds": 40.0,
            "timings": {"llm": 3.0, "gpu_job": 30.0},
            "started": "2026-12-06T10:00:00+00:00",
            "results": [{"kind": "ncu", "launches": [{"name": "k", "time_ms": 0.5, "dram_pct": 60.0}]}],
        }
        (d / f"iter{i}").mkdir(parents=True)
        (d / f"iter{i}" / "result.json").write_text(json.dumps(record))
        (d / f"iter{i}" / "reply.md").write_text(f"reply {i}")
    if done:
        reps = [0.9 + 0.001 * i for i in range(20)]
        report = {"sha": "s2", "size": "L", "canon_run": "api-t1", "outcome": "ok", "ms": 0.9, "gpu_seconds": 20}
        report |= {"reps_ms": reps, "driver": "615.71.09", **api_loop.median_ci(reps)}
        reference = {**report, "sha": "b", "canon_run": "api-t1-ours", "ms": 1.0, "reps_ms": [x + 0.1 for x in reps]}
        reference |= api_loop.median_ci(reference["reps_ms"])
        summary = {
            "kernel": name,
            "dwarf": "grids",
            "best_iteration": 2,
            "best_sha": "s2",
            "iter1_ms": 2.0,
            "best_ms": 1.0,
            "had_ours": False,
            "report": report,
            "reference": reference,
        }
        (d / "summary.json").write_text(json.dumps(summary))
    return d


@pytest.fixture
def schema() -> Iterator[str]:
    name = f"test_{secrets.token_hex(4)}"
    yield name
    with psycopg.connect(URL, prepare_threshold=None) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")


def query(schema: str, sql: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(URL, prepare_threshold=None) as conn:
        return conn.execute(sql.format(s=schema)).fetchall()


def test_uploads_repeat_unchanged_and_the_views_answer(schema: str, tmp_path: pathlib.Path) -> None:
    db = campaign_db.Database(URL, schema=schema, runner="ana")
    db.join(SETTINGS, [("grids", "a"), ("grids", "b")])
    folder = kernel_folder(tmp_path, "a", done=True)
    assert db.upload(folder, SETTINGS, backfill=True)  # db-sync's upload of a kernel nobody claimed
    assert db.upload(folder, SETTINGS, backfill=True)  # the same rows again: nothing doubles
    counts = query(
        schema,
        "SELECT (SELECT count(*) FROM {s}.iterations), (SELECT count(*) FROM {s}.calls), "
        "(SELECT count(*) FROM {s}.launches), (SELECT count(*) FROM {s}.measurements)",
    )
    assert counts == [(2, 2, 2, 2)]
    rows = query(
        schema,
        "SELECT kernel, status, ok_count, best_ms, report_ms, speedup_best_vs_iter1, prompt_tokens "
        "FROM {s}.kernel_results ORDER BY kernel",
    )
    assert rows == [("a", "done", 2, 1.0, 0.9, 2.0, 200), ("b", "pending", None, None, None, None, None)]
    assert query(schema, "SELECT roof_pct, llm_s, raw->>'sha' FROM {s}.iterations WHERE iteration = 1") == [
        (61.0, 3.0, "s1")
    ]
    stats = query(
        schema,
        "SELECT report_reps, round(report_median_ms::numeric, 4), llm_vs_ours, round(speedup_llm_vs_ours::numeric, 3), "
        "mann_whitney_p < 1e-6, report_driver FROM {s}.kernel_results WHERE kernel = 'a'",
    )
    assert stats == [(20, Decimal("0.9095"), "llm_faster", Decimal("1.110"), True, "615.71.09")]
    other = dict(SETTINGS, iterations=5)
    with pytest.raises(campaign_db.DatabaseError, match="other settings"):
        campaign_db.Database(URL, schema=schema, runner="bo").join(other, [])


def test_claims_never_hand_one_kernel_to_two_runners(schema: str, tmp_path: pathlib.Path) -> None:
    kernels = [("grids", f"k{n}") for n in range(6)]
    campaign_db.Database(URL, schema=schema, runner="setup").join(SETTINGS, kernels)
    runners = [campaign_db.Database(URL, schema=schema, runner=f"r{n}") for n in range(6)]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        got = list(pool.map(lambda db: db.claim("t1"), runners))
    assert sorted(got) == [k for _, k in kernels]
    assert runners[0].claim("t1") == got[0]  # a resumed runner gets its own unfinished kernel back first
    assert runners[0].claim("t1", [got[0]]) is None  # nothing else is free
    assert runners[0].release("t1") == [got[0]]
    assert runners[1].claim("t1", [got[1]]) == got[0]
    assert runners[1].progress("t1") == {"running": 6}


def test_errors_name_no_secret(schema: str) -> None:
    db = campaign_db.Database(URL.replace("@", "x@", 1), schema=schema)  # a wrong password
    with pytest.raises(campaign_db.DatabaseError) as e:
        db.progress("t1")
    assert URL not in str(e.value) and "neon.tech" not in str(e.value)


def test_an_upload_never_takes_a_kernel_from_whoever_holds_it(schema: str, tmp_path: pathlib.Path) -> None:
    ana, bo = (campaign_db.Database(URL, schema=schema, runner=r) for r in ("ana", "bo"))
    ana.join(SETTINGS, [("grids", "a")])
    assert ana.claim("t1") == "a"
    stale = kernel_folder(tmp_path / "ana", "a", done=False)
    assert ana.upload(stale, SETTINGS)
    assert ana.release("t1") == ["a"]
    assert bo.claim("t1") == "a"
    fresh = kernel_folder(tmp_path / "bo", "a", done=False)
    (fresh / "iter2" / "result.json").unlink()  # bo is one iteration in
    assert bo.upload(fresh, SETTINGS)
    assert not ana.upload(stale, SETTINGS)  # ana's old folder changes nothing
    assert not ana.upload(stale, SETTINGS, backfill=True)
    assert query(schema, "SELECT status, runner FROM {s}.kernels") == [("running", "bo")]
    assert query(schema, "SELECT count(*), max(runner) FROM {s}.iterations") == [(1, "bo")]  # replaced, not merged
    assert ana.claim("t1") is None
    bo_done = kernel_folder(tmp_path / "bo2", "a", done=True)
    assert bo.upload(bo_done, SETTINGS)
    assert not bo.upload(fresh, SETTINGS)  # an older copy never undoes a finished kernel
    assert query(schema, "SELECT status, (SELECT count(*) FROM {s}.iterations) FROM {s}.kernels") == [("done", 2)]


def test_a_view_whose_columns_changed_is_made_anew(schema: str) -> None:
    campaign_db.Database(URL, schema=schema).progress("t1")
    with psycopg.connect(URL, prepare_threshold=None) as conn:
        conn.execute(f"DROP VIEW {schema}.kernel_results, {schema}.iteration_results")
        conn.execute(f"CREATE VIEW {schema}.iteration_results AS SELECT 1 AS old_column")
    assert campaign_db.Database(URL, schema=schema).progress("t1") == {}
    assert query(schema, "SELECT count(*) FROM {s}.kernel_results") == [(0,)]


def test_a_kernel_whose_runner_went_silent_is_taken_over(schema: str, tmp_path: pathlib.Path) -> None:
    ana, bo = (campaign_db.Database(URL, schema=schema, runner=r) for r in ("ana", "bo"))
    ana.join(SETTINGS, [("grids", "a"), ("grids", "b")])
    assert ana.claim("t1") == "a"
    assert ana.upload(kernel_folder(tmp_path / "ana", "a", done=False), SETTINGS)  # a heartbeat
    assert bo.claim("t1") == "b" and bo.claim("t1", ["b"]) is None  # a is running, b is bo's
    hours = campaign_db.STALE_HOURS + 1
    query(
        schema,
        f"UPDATE {{s}}.kernels SET heartbeat_at = now() - interval '{hours} hours' WHERE kernel = 'a' RETURNING 1",
    )
    assert bo.claim("t1", ["b"]) == "a"  # ana's laptop died: bo restarts it
    assert not ana.upload(tmp_path / "ana" / "a", SETTINGS)  # ana coming back changes nothing
    assert query(schema, "SELECT kernel, status, runner, version FROM {s}.kernels ORDER BY 1") == [
        ("a", "running", "bo", "v1"),
        ("b", "running", "bo", "v1"),
    ]
    assert query(schema, "SELECT DISTINCT version FROM {s}.iteration_results") == [("v1",)]


def test_a_finishing_runner_takes_back_only_its_own_unfinished_kernels(schema: str) -> None:
    ana = campaign_db.Database(URL, schema=schema, runner="ana")
    ana.join(SETTINGS, [("grids", "a"), ("grids", "b")])
    assert ana.claim("t1", own_only=True) is None  # nothing of hers yet, and b, a are new
    assert ana.claim("t1") == "a"
    assert ana.claim("t1", own_only=True) == "a"  # a resumed run finishing up gets a back
    assert ana.claim("t1", ["a"], own_only=True) is None  # but never b
    assert ana.progress("t1") == {"pending": 1, "running": 1}
