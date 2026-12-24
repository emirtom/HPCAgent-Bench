# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/triton_pipeline/api_loop.py and api_campaign.py on a scratch repo, a scripted LLM server and
stand-in pipeline tools.

No network, no key, no cluster: site.sh, sync.sh, gpu.sh, todo.sh and ssh are replaced by small scripts. gpu.sh
plays back a per-kernel plan of outcomes (``ok <M ms>``, ``val``, ``timeout``, ``state``) and records how many jobs
ran at once.
"""

import csv
import dataclasses
import http.server
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "helpers" / "scripts" / "triton_pipeline"


def load(name: str) -> types.ModuleType:
    """Import a tool by file; registered in sys.modules so the next tool's ``import <name>`` finds it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load("llm_api")
api_smoke = load("api_smoke")
api_loop = load("api_loop")
campaign_db = load("campaign_db")
api_campaign = load("api_campaign")

CODE = "import triton\n\n\ndef kernel(a, out):\n    pass\n"
GOOD = f"## Hypothesis\nTile it by 128 rows.\n\n```python\n{CODE}```\n"
SC = api_smoke.SC

GPU = r"""
import fcntl, json, os, pathlib, sys, time
args = sys.argv[1:]
minutes = None
if args[0] == "-t":
    minutes, args = args[1], args[2:]
slot, sha, kernel, steps = args[0], args[1], args[2], args[3:]
state = pathlib.Path(os.environ["FAKE_STATE"])
with open(state / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    plan = json.loads((state / "plan.json").read_text())
    todo = plan.get(kernel) or ["ok 1.0"]
    step = todo.pop(0) if len(todo) > 1 else todo[0]
    plan[kernel] = todo
    (state / "plan.json").write_text(json.dumps(plan))
    running = int((state / "running").read_text() or 0) + 1 if (state / "running").exists() else 1
    (state / "running").write_text(str(running))
    peak = int((state / "peak").read_text()) if (state / "peak").exists() else 0
    (state / "peak").write_text(str(max(peak, running)))
    with open(state / "gpu_calls.jsonl", "a") as f:
        f.write(json.dumps({"slot": slot, "sha": sha, "kernel": kernel, "steps": steps, "minutes": minutes,
                            "stop_on_fail": os.environ.get("PIPELINE_STOP_ON_FAIL")}) + "\n")
time.sleep(float(os.environ.get("FAKE_GPU_SLEEP", "0")))
kind, *rest = step.split()
ms = float(rest[0]) if rest else 1.0
def row(preset, status="SUCCESS", median=None):
    print("RESULT " + json.dumps({"kind": "harness", "kernel": kernel, "sha": sha, "preset": preset,
                                  "dtype": "float32", "status": status, "median_ms": median, "reason": ""}))
print(f"job start: {int(time.time())}")
print("== revision check")
print("host: node01  gpu: NVIDIA GeForce RTX 5060 Ti, 615.71.09, 12.0  CUDA_VISIBLE_DEVICES=0")
print("REVISION CHECK OK")
print("torch 2.14.1+cu132 cuda 13.2 triton 3.8.0")
state_line = "2805 MHz, 3090 MHz, 13801 MHz, 14001 MHz, 52.30 W, 180.00 W, 45, Enabled, Default, 0x0000000000000000"
print(f"gpu state: idle: {state_line}")
if steps[0].startswith("report:"):
    _, label, run = steps[0].split(":")
    print(f"== step {steps[0]}")
    row(label, median=ms)
    print(f"gpu state: {label}: {state_line}")
    reps = [ms * (1 + 0.002 * (i - 9.5)) for i in range(20)]  # median ms, ranks 6 and 15 at ms * (1 -+ 0.009)
    print("CANON " + json.dumps({"run": run, "kernel": kernel, "preset": label, "timer": "cuda_events",
                                 "median_ms": ms, "reps_ms": reps}))
elif kind == "ok" or kind == "state":
    target = steps[1].split(":")[1]
    print("== step S"); row("S", median=ms / 2); print("== step done S 12s")
    print(f"== step preset:{target}"); row(target, median=ms); print(f"== step done preset:{target} 20s")
    if f"ncu-full:{target}" in steps:
        print(f"== step ncu:{target}")
        launch = {"name": "toy_kernel", "time_ms": 0.91234567, "read_MB": 300.0, "write_MB": 100.0, "l2_MB": 500.0,
                  "dram_pct": 61.234, "sm_pct": 12.5, "regs": 168.0, "warps_active_pct": 33.3}
        print("RESULT " + json.dumps({"kind": "ncu", "kernel": kernel, "sha": sha, "preset": target,
                                      "params": {"N": 4096}, "kernel_time_ms": 0.91234567, "dram_read_MB": 300.0,
                                      "dram_write_MB": 100.0, "l2_MB": 500.0, "flops": {"fp32": 1.0e9},
                                      "launches": [launch]}))
        print(f"== step done ncu:{target} 15s")
        print(f"== step ncu-full:{target}")
        if kind == "state":
            print("MODULE STATE ERROR: _cache changed between calls")
        else:
            print("DIGEST: occupancy limited by registers (168 per thread)")
            print("RESULT " + json.dumps({"kind": "ncu-full", "kernel": kernel, "sha": sha, "report": "r"}))
elif kind == "val":
    print("== step S"); row("S", status="FAILED", median=0.4)
    print("== harness log (last 80 lines)")
    print("VALIDATION FAILED: out max abs error 3.2 > 1e-5")
    print("== end harness log")
with open(state / "lock", "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (state / "running").write_text(str(int((state / "running").read_text()) - 1))
"""

SSH = r"""#!/bin/bash
echo "ssh $*" >>"$FAKE_STATE/ssh.txt"
if [ -e "$FAKE_STATE/ssh_down_once" ]; then rm "$FAKE_STATE/ssh_down_once"; echo "connection refused"; exit 255; fi
case "$*" in
  *PREFLIGHT*)
    [ -z "${FAKE_OLD_TOOLS:-}" ] && echo "PREFLIGHT OK"
    ;;
  *roofline.py*)
    echo "Hardware roofline at preset M"
    echo "| SHA | harness S | harness M | GPU ms | GPU share M | exec GFLOP | DRAM MB | L2 MB | FLOP/B DRAM | FLOP/B L2 | compute | L2 | DRAM | bound | % of roof |"
    echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    echo "| abc | 0.5 | 1.0 | 0.9 | 90% | 1.00 | 400.0 | 500.0 | 0.00 | 0.00 | 5% | 20% | 61% | DRAM | 61% |"
    ;;
  *sacctmgr*)
    [ -z "${FAKE_NO_ACCOUNT:-}" ] && echo dphpc
    echo other
    ;;
  *pytest*)
    if [ -e "$FAKE_STATE/static_fail_once" ]; then rm "$FAKE_STATE/static_fail_once"; echo "1 failed, 1 passed: module global _cache"; exit 1; fi
    echo "2 passed in 0.5s"
    ;;
esac
"""


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, capture_output=True).stdout


def write(path: pathlib.Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mode is not None:
        path.chmod(mode)


def add_kernel(sc: pathlib.Path, dwarf: str, name: str, reference: str, manifest: str = "") -> pathlib.Path:
    d = sc / dwarf / name
    write(d / f"{name}.yaml", f"name: {name}\nparameters: {{S: {{N: 4}}}}\n{manifest}")
    write(d / f"{name}.py", "def initialize(N): ...\n")
    write(d / f"{name}_numpy.py", f"def kernel(a, out):\n    {reference}\n")
    return d


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A scratch main checkout: four open kernels (two of them BLAS or sparse) and one with our Triton file."""
    main = tmp_path / "main"
    sc = main / SC
    write(main / api_smoke.AGENT, (ROOT / api_smoke.AGENT).read_text())
    write(
        main / api_smoke.AUTHORING,
        "# Authoring Triton kernels\n\n## Precision\n\nValidate at float64.\n\n## Check and time it\n\n-d float64\n",
    )
    write(main / api_smoke.HELPERS, "def powers_of_2(): ...\n")
    write(main / api_smoke.PILOT, "# THE PILOT\n")
    write(main / api_smoke.PILOT_FALLBACK, "# THE FALLBACK PILOT\n")
    for name in ("toy", "toy2", "toy3"):
        add_kernel(sc, "structured_grids", name, "out[:] = a + 1")
    add_kernel(sc, "dense_linear_algebra", "mm", "out[:] = a @ a")
    add_kernel(sc, "sparse_linear_algebra", "sp", "out[:] = a", manifest="layouts:\n  a: {offered: [csr]}\n")
    d = add_kernel(sc, "map_reduce", "ours", "out[:] = a * 2")
    write(d / "ours_triton.py", "# OUR HAND-GUIDED KERNEL\n")
    git(main, "init", "-q", "-b", "main")
    git(main, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(main, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    return main


@pytest.fixture
def state(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    s = tmp_path / "state"
    s.mkdir()
    (s / "plan.json").write_text("{}")
    monkeypatch.setenv("FAKE_STATE", str(s))
    return s


@pytest.fixture
def tools(tmp_path: pathlib.Path, state: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    d = tmp_path / "tools"
    write(
        d / "site.sh",
        "export PIPELINE_SSH=fake-cluster PIPELINE_BATCHES=/scratch/batches PIPELINE_TOOLS=/scratch/tools "
        f"PIPELINE_LEDGER=/scratch/ledger PIPELINE_RESULTS={tmp_path / 'results'}\n",
    )
    write(d / "sync.sh", f'echo "sync $*" >>{state / "sync.txt"}\necho "SYNCED /scratch/batches/$2 $3"\n')
    write(d / "gpu_fake.py", GPU)
    write(d / "gpu.sh", f'exec {sys.executable} {d / "gpu_fake.py"} "$@"\n')
    write(
        d / "todo.sh",
        'if [ "${1:-}" = --done ]; then echo "map_reduce ours"; else\n'
        "printf 'dense_linear_algebra mm\\nsparse_linear_algebra sp\\nstructured_grids toy\\n"
        "structured_grids toy2\\nstructured_grids toy3\\n'; fi\n",
    )
    write(d / "bin" / "ssh", SSH, 0o755)
    monkeypatch.setenv("PATH", f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}")
    for var in ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME"):
        monkeypatch.setenv(var, "t")
    for var in ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL"):
        monkeypatch.setenv(var, "t@t")
    monkeypatch.setenv("FAKE_KEY", "secret")
    return d


def plan(state: pathlib.Path, **kernels: list[str]) -> None:
    (state / "plan.json").write_text(json.dumps(kernels))


def gpu_calls(state: pathlib.Path) -> list[dict[str, Any]]:
    path = state / "gpu_calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class Server:
    """A scripted chat server: queued replies first, then GOOD for every request."""

    def __init__(self) -> None:
        self.replies: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_GET(self) -> None:  # the models list
                data = json.dumps({"data": [{"id": "m/x"}, {"id": "m/y"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with server.lock:
                    server.requests.append(body)
                    text = server.replies.pop(0) if server.replies else GOOD
                usage = {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 20},
                    "prompt_tokens_details": {"cached_tokens": 60},
                }
                if body.get("stream"):  # server-sent events, as vLLM sends them: the text in two pieces, then usage
                    half = len(text) // 2
                    events = [
                        {"model": "served", "choices": [{"delta": {"content": text[:half]}}]},
                        {"model": "served", "choices": [{"delta": {"content": text[half:]}, "finish_reason": "stop"}]},
                        {"model": "served", "choices": [], "usage": usage},
                    ]
                    data = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
                    content_type = "text/event-stream"
                else:
                    data = json.dumps(
                        {
                            "model": "served",
                            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                            "usage": usage,
                        }
                    ).encode()
                    content_type = "application/json"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def user(self, i: int) -> str:
        return str(self.requests[i]["messages"][-1]["content"])


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    server = Server()
    real = api_loop.llm_api.connect

    def connect(*, model: str | None, log: pathlib.Path, **_: object) -> object:
        return real(base_url=server.url, api_key_env="FAKE_KEY", model=model, log=log)

    monkeypatch.setattr(api_loop.llm_api, "connect", connect)
    yield server
    server.httpd.shutdown()


def config(repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path, **extra: Any) -> Any:  # noqa: ANN401
    base = git(repo, "rev-parse", "HEAD").strip()
    values: dict[str, Any] = {"retry_wait_s": 0.0, "model": "m/x", **extra}
    values.setdefault("tree", api_campaign.export_base(repo, base, tmp_path / "res"))
    return api_loop.Config(campaign="c1", repo=repo, base=base, results=tmp_path / "res", tools=tools, **values)


def run(cfg: Any, kernel: str = "toy", stop: Callable[[], bool] = lambda: False) -> Any:  # noqa: ANN401
    return api_loop.run_kernel(cfg, kernel, "c1-w1", stop=stop)


# -- api_loop -----------------------------------------------------------------------------------------------------


def test_five_iterations_keep_the_best_and_feed_every_analysis_forward(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, toy=["ok 2.0", "val", "ok 1.0", "ok 1.5", "timeout", "ok 1.1"])
    summary = run(config(repo, tools, tmp_path))
    assert summary["outcomes"] == ["ok", "validation_failed", "ok", "ok", "timeout"]
    assert summary["target"] == "L"
    assert (summary["best_iteration"], summary["best_ms"], summary["iter1_ms"]) == (3, 1.0, 2.0)
    assert (summary["report"]["size"], summary["report"]["ms"], summary["report"]["canon_run"]) == ("L", 1.1, "api-c1")
    assert summary["reference"] is None
    assert summary["best_bound"] == "DRAM" and summary["best_roof_pct"] == "61%"
    assert summary["prompt_tokens"] == 500 and summary["completion_tokens"] == 250
    assert len(llm.requests) == 5
    first = llm.user(0)
    assert "Your earlier attempts" not in first and "which design you chose" in first
    # Attempt 3 sees attempt 2's failure (log and hypothesis) and attempt 1 as the best, with its measurements.
    third = llm.user(2)
    assert "Best so far: attempt 1" in third
    assert "VALIDATION FAILED: out max abs error 3.2" in third and "Tile it by 128 rows." in third
    assert "occupancy limited by registers" in third and "| DRAM | 61% |" in third
    assert "| 2 | validation_failed |" in third
    # Attempt 5 builds on attempt 3 and is told that attempt 4 validated but was slower.
    fifth = llm.user(4)
    assert "Best so far: attempt 3" in fifth and "validated but was slower: L 1.500 ms" in fifth
    assert "| 4 | ok | 0.750 | 1.500 | 1.50x |" in fifth
    assert len({r["seed"] for r in llm.requests}) == 5
    calls = gpu_calls(state)
    assert len(calls) == 6 and all(c["slot"] == "c1-w1" and c["minutes"] == "10" for c in calls)
    assert all(c["stop_on_fail"] == "1" for c in calls)
    assert calls[0]["steps"] == ["S", "preset:L", "ncu:L", "ncu-full:L"] and calls[-1]["steps"] == ["report:L:api-c1"]
    assert "Validation must pass at S and L; speed is the harness median at preset L." in third
    assert (
        "runs as fast as you can make it" in third
        and "what the measurements above show" in third
        and "attempt 3 of" not in third
    )
    assert all(r.get("stream") for r in llm.requests)  # the platform ends unstreamed requests after 301 s
    system = llm.requests[0]["messages"][0]["content"]
    assert "timed and profiled at preset L; the reported number is a fresh measurement at L" in system
    assert "At L most working sets" in system
    assert "graded sizes are presets S and M" not in system
    assert calls[-1]["sha"] == summary["best_sha"]
    assert summary["refs"] == "refs/campaign/c1/toy" and summary["truncated_replies"] == 0
    refs = git(repo, "for-each-ref", "--format=%(refname)", "refs/campaign/c1/toy").split()
    assert refs == [f"refs/campaign/c1/toy/iter{i}" for i in range(1, 6)]
    # Each attempt is the base plus the kernel file and nothing else.
    base = git(repo, "rev-parse", "HEAD").strip()
    assert git(repo, "rev-parse", f"{summary['best_sha']}^").strip() == base
    changed = git(repo, "diff", "--name-only", base, summary["best_sha"]).split()
    assert changed == [f"{SC.as_posix()}/structured_grids/toy/toy_triton.py"]
    assert (tmp_path / "res/toy/iter3/kernel.py").read_text() == CODE
    assert "occupancy" in (tmp_path / "res/toy/iter3/digest.txt").read_text()
    # Everything about the run is logged: tokens, time per phase and per GPU step, and the profile of each attempt.
    assert summary["reasoning_tokens"] == 100 and summary["cached_tokens"] == 300 and summary["llm_calls"] == 5
    assert {"llm", "commit", "sync", "static_tests", "gpu", "gpu_queue", "gpu_job", "roofline"} <= set(
        summary["timings"]
    )
    third_record = json.loads((tmp_path / "res/toy/iter3/result.json").read_text())
    assert third_record["step_seconds"] == {"S": 12, "preset:L": 20, "ncu:L": 15}
    assert third_record["ncu"]["kernel_time_ms"] == 0.9123 and third_record["ncu"]["launch_count"] == 1
    assert third_record["ncu"]["launches"][0] == {
        "name": "toy_kernel",
        "time_ms": 0.9123,
        "dram_pct": 61.2,
        "sm_pct": 12.5,
        "regs": 168.0,
        "warps_active_pct": 33.3,
    }
    call = third_record["calls"][0]
    assert (call["reasoning_tokens"], call["cached_tokens"], call["finish_reason"]) == (20, 60, "stop")
    assert third_record["roofline_cells"]["bound"] == "DRAM" and "gpu_job" in third_record["timings"]
    log = (tmp_path / "res/toy/log.md").read_text()
    assert "| 3 | ok | 0.500 | 1.000 | DRAM | 61% | 100 | 50 | 20 | 1 |" in log
    assert "- **ncu at L:** kernel time 0.912 ms over 1 launches; DRAM read 300 MB, write 100 MB" in log
    assert "`toy_kernel` 0.912 ms, DRAM 61.2%, SM 12.5%, 168.0 registers" in log
    assert "- **Report (api-c1):** ok, L 1.100 ms" in log and "occupancy limited by registers" in log


def test_independent_attempts_all_get_the_first_prompt_and_the_best_is_kept(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, toy=["ok 2.0", "val", "ok 1.0", "ok 1.5", "ok 1.1"])
    summary = run(config(repo, tools, tmp_path, iterations=4, independent=True))
    assert summary["outcomes"] == ["ok", "validation_failed", "ok", "ok"]
    assert (summary["best_iteration"], summary["best_ms"], summary["report"]["ms"]) == (3, 1.0, 1.1)
    assert len(llm.requests) == 4
    assert all(r["messages"] == llm.requests[0]["messages"] for r in llm.requests)
    assert "Your earlier attempts" not in llm.user(3)
    assert len({r["seed"] for r in llm.requests}) == 4
    assert "Attempts are independent" in (tmp_path / "res/toy/log.md").read_text()


def test_ablations_leave_one_part_out_of_the_prompt_and_still_record_it(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    def prompts(name: str, **ablation: bool) -> list[list[dict[str, str]]]:
        plan(state, toy=["ok 2.0", "ok 1.0", "val", "ok 1.1"])
        before = len(llm.requests)
        cfg = config(repo, tools, tmp_path, iterations=3, **ablation)
        run(api_loop.dataclasses.replace(cfg, campaign=name, results=tmp_path / name))
        return [r["messages"] for r in llm.requests[before:]]

    full, times, bare = prompts("full"), prompts("times", no_profile=True), prompts("bare", no_knowledge=True)
    assert times[0] == full[0]  # attempt 1 has no feedback to leave out
    for a, b in zip(full[1:], times[1:], strict=True):
        start, end = "Hardware roofline at L", "Its code:"
        text = a[1]["content"]
        assert text.count(start) == 1 and "Nsight Compute digest" in text
        assert b[1]["content"] == text[: text.index(start)] + text[text.index(end, text.index(start)) :]
        assert b[0] == a[0]
    for a, b in zip(full, bare, strict=True):
        assert a[0]["content"] == b[0]["content"] + "\n\n" + api_loop.KNOWLEDGE and a[1] == b[1]
    record = json.loads((tmp_path / "times/toy/iter1/result.json").read_text())
    assert record["roofline"] and record["digest"]
    assert "leaves out the roofline" in (tmp_path / "times/toy/log.md").read_text()
    assert "leaves out the knowledge base" in (tmp_path / "bare/toy/log.md").read_text()


def test_errors_only_shows_no_time_and_no_ranking() -> None:
    def attempt(i: int, outcome: str, ms: float | None, error: str = "") -> dict[str, Any]:
        medians = {"S": 7.125, "L": ms}
        code = "".join(f"line{n} = {n}\n" for n in range(30)) + f"version = {i}\n"
        extra = {"roofline": "ROOF", "digest": "DIGEST", "hypothesis": f"idea {i}"}
        return {"iteration": i, "outcome": outcome, "medians": medians, "code": code, "error": error, **extra}

    kernel = api_loop.Kernel("toy", "map_reduce", "toy", "toy_triton.py", False)
    log = "x: numeric mismatch: 3 of 9 elements, max rel error 1.0e+00\nTriton - default - median: 7.125ms\n"
    done = [attempt(1, "ok", 3.5), attempt(2, "ok", 9.25), attempt(3, "validation_failed", None, log)]
    base = [{"role": "system", "content": api_smoke.system_message(ROOT)}, {"role": "user", "content": "TASK"}]
    text = api_loop.build_messages(base, kernel, done, 10, errors_only=True)[1]["content"]
    for hidden in ("3.5", "9.25", "7.125", "median:", "ROOF", "DIGEST", "best", "slower"):
        assert hidden not in text, hidden
    assert "### Latest validated attempt: 2" in text and "version = 2" in text  # the latest, not the fastest
    assert "numeric mismatch: 3 of 9" in text and "validated -> this attempt" in text and "+version = 3" in text
    assert text.count("| idea ") == 3
    first = api_loop.build_messages(base, kernel, [], 10, errors_only=True)
    assert first == api_loop.build_messages(base, kernel, [], 10)
    text = api_loop.build_messages(base, kernel, done[:2], 10, errors_only=True)[1]["content"]
    assert "### Latest attempt" not in text and "version = 2" in text and "version = 1" not in text


def test_a_static_failure_gets_one_free_retry(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    (state / "static_fail_once").touch()
    summary = run(config(repo, tools, tmp_path, iterations=2))
    assert summary["outcomes"] == ["ok", "ok"]
    assert len(llm.requests) == 3  # iteration 1 needed two calls
    retry = llm.requests[1]["messages"]
    assert retry[-2]["role"] == "assistant" and "module global _cache" in retry[-1]["content"]
    assert len(gpu_calls(state)) == 3  # two iterations and the re-measurement


def test_two_replies_without_code_count_as_one_iteration(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    llm.replies += ["I cannot.", "Still no."]
    summary = run(config(repo, tools, tmp_path, iterations=2))
    assert summary["outcomes"] == ["no_code", "ok"]
    assert "no ```python block" in llm.requests[1]["messages"][-1]["content"]
    assert "outcome no_code" in llm.user(2)
    assert len(gpu_calls(state)) == 2


def test_an_infrastructure_failure_is_retried_and_never_counts(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    (state / "ssh_down_once").touch()
    summary = run(config(repo, tools, tmp_path, iterations=1))
    assert summary["outcomes"] == ["ok"] and len(llm.requests) == 1


def test_an_infrastructure_failure_that_persists_stops_the_kernel(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    write(tools / "sync.sh", "echo 'scp: connection closed'; exit 1\n")
    assert run(config(repo, tools, tmp_path, iterations=1, infra_retries=2)) is None
    status = json.loads((tmp_path / "res/toy/state.json").read_text())
    assert status["status"] == "infra_error" and "sync.sh" in status["error"]
    assert not (tmp_path / "res/toy/iter1/result.json").exists()


def test_a_kernel_that_keeps_state_is_never_the_best(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, toy=["state 0.5", "ok 1.0", "ok 1.0"])
    summary = run(config(repo, tools, tmp_path, iterations=2))
    assert summary["outcomes"] == ["module_state", "ok"] and summary["best_iteration"] == 2
    assert "module-level state" in llm.user(1)


def test_a_stopped_kernel_resumes_at_its_next_iteration(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    cfg = config(repo, tools, tmp_path, iterations=4)
    res = tmp_path / "res" / "toy"
    assert run(cfg, stop=lambda: (res / "iter2" / "result.json").exists()) is None
    first_two = [(res / f"iter{i}" / "result.json").read_text() for i in (1, 2)]
    summary = run(cfg)
    assert summary["outcomes"] == ["ok"] * 4 and len(llm.requests) == 4
    assert [(res / f"iter{i}" / "result.json").read_text() for i in (1, 2)] == first_two
    assert run(cfg) == summary  # a finished kernel is not run again
    assert len(llm.requests) == 4


def test_a_run_killed_mid_iteration_reuses_the_saved_reply_and_gpu_job(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = config(repo, tools, tmp_path, iterations=2)
    res = tmp_path / "res" / "toy"
    real = api_loop.Runner.roofline

    def disconnect(self: Any, sha: str) -> str:  # noqa: ANN401
        raise KeyboardInterrupt  # killed after the GPU job of iteration 1, before its result.json

    monkeypatch.setattr(api_loop.Runner, "roofline", disconnect)
    with pytest.raises(KeyboardInterrupt):
        run(cfg)
    assert (len(llm.requests), len(gpu_calls(state))) == (1, 1)
    assert (res / "iter1" / "call0.json").exists() and not (res / "iter1" / "result.json").exists()
    monkeypatch.setattr(api_loop.Runner, "roofline", real)
    summary = run(cfg)
    # Iteration 1 made no second call and no second job (its redone commit has the saved job's SHA): only
    # iteration 2 and the report are new.
    assert len(llm.requests) == 2 and len(gpu_calls(state)) == 3
    first = json.loads((res / "iter1" / "result.json").read_text())
    assert first["outcome"] == "ok" and first["calls"][0]["resumed"] is True
    assert first["sha"] == json.loads((res / "iter1" / "gpu.json").read_text())["sha"]
    assert {"llm", "gpu", "gpu_job"} <= set(first["timings"])  # the saved phases count again
    # A run killed after the report reuses it: summary.json is written again with no new job or call.
    (res / "summary.json").unlink()
    assert run(cfg)["report"] == summary["report"]
    assert len(llm.requests) == 2 and len(gpu_calls(state)) == 3


def test_the_prompt_puts_shared_material_first_and_fits_one_shot_calls(
    repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    tree = config(repo, tools, tmp_path).base_tree()
    base = api_loop.campaign_prompt(tree, "toy")
    user = base[1]["content"]
    assert user.startswith("## How the harness calls a Triton module")
    assert user.index("## Our conventions") < user.index("## Your task") < user.index("## The kernel: manifest")
    other = api_loop.campaign_prompt(tree, "toy2")[1]["content"]
    assert user[: user.index("## Your task")] == other[: other.index("## Your task")]
    first = api_loop.build_messages(base, api_loop.describe(tree, "toy"), [], 5)[1]["content"]
    assert "Write a correct Triton implementation of this kernel that runs as fast as you can make it" in first
    assert "You get 5" not in first and "earlier attempts" not in first


def test_our_hand_guided_kernel_is_regenerated_and_measured_for_comparison(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, ours=["ok 3.0", "ok 2.9", "ok 1.2"])
    cfg = config(repo, tools, tmp_path, iterations=1)
    summary = run(cfg, "ours")
    assert summary["had_ours"] is True and "OUR HAND-GUIDED" not in llm.user(0)
    assert summary["reference"]["sha"] == cfg.base
    assert (summary["reference"]["size"], summary["reference"]["ms"]) == ("L", 1.2)
    assert gpu_calls(state)[-1] == {**gpu_calls(state)[-1], "sha": cfg.base, "steps": ["report:L:api-c1-ours"]}
    report = summary["report"]
    assert summary["reference"]["n"] == 20 and summary["reference"]["median_ms"] == pytest.approx(1.2)
    assert (report["n"], report["median_ms"], report["timer"]) == (20, pytest.approx(2.9), "cuda_events")
    assert (report["ci_low_ms"], report["ci_high_ms"]) == (pytest.approx(2.9 * 0.991), pytest.approx(2.9 * 1.009))
    assert (
        report["ci_level"] == 0.9586 and report["driver"] == "615.71.09" and report["gpu_state"]["L"]["sm_mhz"] == 2805
    )
    c = summary["comparison"]
    assert (c["verdict"], c["speedup"], c["same_node"], c["same_driver"]) == (
        "ours_faster",
        pytest.approx(1.2 / 2.9),
        True,
        True,
    )
    assert c["speedup_low"] < c["speedup"] < c["speedup_high"] and c["mann_whitney_p"] < 1e-6
    assert "**LLM vs ours:** ours_faster" in (cfg.results / "ours" / "log.md").read_text()
    kernel = campaign_db.rows_of(cfg.results / "ours", {"campaign": "c1"}, runner="me")["kernels"][0]
    assert kernel["comparison"] == c


def test_report_statistics_assume_no_distribution() -> None:
    ci = api_loop.median_ci([float(x) for x in range(20, 0, -1)])
    assert ci == {"n": 20, "median_ms": 10.5, "ci_low_ms": 6.0, "ci_high_ms": 15.0, "ci_level": 0.9586}
    assert api_loop.median_ci([1.0] * 5) is None  # no interval from 5 samples
    assert api_loop.median_ci([3.0, 1.0, 2.0, 6.0, 5.0, 4.0])["ci_level"] == 0.9688
    # scipy.stats.mannwhitneyu(a, b, method="asymptotic") gives the same p-values
    a, b = [1.0 + 0.01 * i for i in range(20)], [1.1 + 0.01 * i for i in range(20)]
    assert api_loop.mann_whitney_p(a, b) == pytest.approx(3.6926726575382554e-05)
    tied = ([1, 2, 2, 3, 3, 3, 4, 5], [2, 3, 4, 4, 5, 6, 6, 7, 8])
    assert api_loop.mann_whitney_p(*tied) == pytest.approx(0.02837271534602894)
    assert api_loop.mann_whitney_p([1.0] * 4, [1.0] * 4) == 1.0
    out = 'gpu state: L: Field "x" is not a valid field to query.\n'
    assert api_loop.gpu_states(out) == {"L": {"raw": 'Field "x" is not a valid field to query.'}}
    report = {"size": "L", "reps_ms": [1.0 + 0.01 * i for i in range(20)]}
    assert (
        api_loop.compare(report, {"size": "L", "reps_ms": [1.05 + 0.01 * i for i in range(20)]})["verdict"] == "overlap"
    )
    assert api_loop.compare(report, {"size": "XL", "reps_ms": report["reps_ms"]}) is None
    assert api_loop.compare(report, {"size": "L", "ms": 1.0}) is None  # measured before the timed runs were kept


def test_the_campaign_leaves_the_checkout_alone_and_prompts_from_the_base(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, toy=["ok 2.0", "ok 1.9"])
    (repo / api_smoke.AUTHORING).write_text("# AN UNCOMMITTED EDIT\n")
    git(repo, "switch", "-q", "-c", "elsewhere")
    status, branches = git(repo, "status", "--porcelain"), git(repo, "branch", "--list")
    assert run(config(repo, tools, tmp_path, iterations=1)) is not None
    assert "AN UNCOMMITTED EDIT" not in llm.user(0) and "# Authoring Triton kernels" in llm.user(0)
    assert git(repo, "status", "--porcelain") == status and git(repo, "branch", "--list") == branches
    assert len(git(repo, "worktree", "list").splitlines()) == 1
    assert not (tmp_path / "res" / "toy" / "git-index").exists()


def test_the_pilot_is_never_its_own_example() -> None:
    assert api_smoke.pilot_for("hotspot") == api_smoke.PILOT
    assert api_smoke.pilot_for("laplacian_stencil_3d") == api_smoke.PILOT_FALLBACK


def test_hypothesis_and_classification() -> None:
    assert api_loop.hypothesis_of("## Hypothesis\nUse  tl.dot.\n\n```python\nx\n```") == "Use tl.dot."
    assert api_loop.hypothesis_of("Plain words first.\n```python\nx\n```") == "Plain words first."
    with pytest.raises(api_loop.InfraError):
        api_loop.classify("== revision check\nREVISION CHECK FAILED; not measuring\n", [])
    with pytest.raises(api_loop.InfraError):
        api_loop.classify("ssh: connect to host: timed out\n", [])
    row = {"kind": "harness", "preset": "S", "status": "ERROR", "median_ms": None, "reason": "x"}
    timeout = "REVISION CHECK OK\n== harness log\nERROR: step TIMEOUT after 540s\n== end harness log\n"
    assert api_loop.classify(timeout, [row])[0] == "timeout"
    assert api_loop.classify("REVISION CHECK OK\n", [row])[0] == "error"
    s_only = {**row, "status": "SUCCESS", "median_ms": 0.5}
    assert api_loop.classify("REVISION CHECK OK\n", [s_only])[0] == "timeout"  # killed before M
    # HPCAgent-Bench 1.0.5 words a failed comparison without "VALIDATION FAILED" (trial1, hotspot attempt 2).
    mismatch = "Triton - default: vs auto: T: numeric mismatch: 1603 of 65536 elements, max rel error 1.033e-02"
    unvalidated = {**row, "status": "UNVALIDATED", "median_ms": 0.688}
    log = f"REVISION CHECK OK\n== harness log (last 80 lines)\n{mismatch}\n== end harness log\n"
    assert api_loop.classify(log, [unvalidated])[0] == "validation_failed"


def test_a_crashed_reference_is_never_the_kernels_failure() -> None:
    """ds-low-full counted 27 iterations as validation_failed when no CPU reference had answered (NUMA refusal)."""
    row = {"kind": "harness", "preset": "S", "status": "FAILED", "median_ms": 1.2, "reason": "x"}
    crashed = (
        "REVISION CHECK OK\n== harness log\nVALIDATION FAILED: cov: cov: no compiled reference answered (numba "
        "reference of cov: RuntimeError: ...)\n== end harness log\n"
    )
    with pytest.raises(api_loop.InfraError, match="no reference answer"):
        api_loop.classify(crashed, [row])
    # Another reference answered and the kernel was judged wrong: the kernel's failure.
    judged = crashed.replace("== end", "Triton - default: vs auto: u: numeric mismatch: 3 of 9 elements\n== end")
    assert api_loop.classify(judged, [row])[0] == "validation_failed"


MANIFEST = """name: Toy
parameters:
  S:
    N: 4
    M: 3  # rows
  L: {N: 40, M: 30}
args:
  u: {shape: "(M + 1, N)", out: true}
  v: {shape: "(N,)", out: true}
  w: {shape: "(nblocks, N)", out: true}
chain_length:
  u: N
"""


def test_the_worst_offender_gets_its_coordinates() -> None:
    assert api_loop.output_shape(MANIFEST, "u", "S") == (4, 4)
    assert api_loop.output_shape(MANIFEST, "u", "L") == (31, 40)
    assert api_loop.output_shape(MANIFEST, "w", "S") is None  # a name the presets do not give
    assert api_loop.output_shape(MANIFEST, "missing", "S") is None
    error = (
        "***** Testing Triton with toy on the L dataset, datatype float32 *****\nTriton - default: vs auto: u: "
        "numeric mismatch: 5 of 1240 elements, max rel error 1e-1, LAPACK test ratio 2e2 (threshold 30); worst "
        "offender index 1239 (got 1.0)"
    )
    note = api_loop.offender_note(error, MANIFEST)
    assert note == "The worst offender, index 1239 of `u` (shape (31, 40) at preset L), is element (30, 39).\n\n"
    assert api_loop.offender_note(error.replace("u: numeric", "v: numeric"), MANIFEST) == ""  # 1-D: index suffices
    assert api_loop.offender_note("no mismatch here", MANIFEST) == ""


def test_the_latest_attempt_is_shown_against_the_best() -> None:
    best_code = "".join(f"line {i}\n" for i in range(40))
    latest_code = best_code.replace("line 20\n", "line twenty\n")
    kernel = api_loop.Kernel("toy", "structured_grids", "toy", "toy_triton.py", has_ours=False)
    base = [{"role": "system", "content": api_smoke.system_message(ROOT)}, {"role": "user", "content": "U"}]
    best = {"iteration": 1, "outcome": "ok", "medians": {"S": 0.1, "L": 2.0}, "code": best_code, "hypothesis": "a"}
    failed = {
        "iteration": 2,
        "outcome": "validation_failed",
        "medians": {},
        "code": latest_code,
        "hypothesis": "b",
        "error": "u: numeric mismatch",
        "offender": "The worst offender, index 7 of `u` (shape (2, 4) at preset S), is element (1, 3).\n\n",
    }
    user = api_loop.build_messages(base, kernel, [best, failed], 10)[1]["content"]
    assert "-line 20\n+line twenty\n" in user and "is element (1, 3)" in user
    assert user.count("line 39") == 1  # only the best's full code; the latest as a diff
    slower = {**failed, "outcome": "ok", "medians": {"L": 3.0}, "error": "", "offender": ""}
    assert "-line 20\n+line twenty\n" in api_loop.build_messages(base, kernel, [best, slower], 10)[1]["content"]
    same = {**slower, "code": best_code}
    assert api_loop.LATEST_SAME in api_loop.build_messages(base, kernel, [best, same], 10)[1]["content"]
    rewritten = {**failed, "code": "".join(f"other {i}\n" for i in range(40))}  # a diff longer than the code
    assert (
        "Its code:\n\n```python\nother 0" in api_loop.build_messages(base, kernel, [best, rewritten], 10)[1]["content"]
    )


def test_a_repeated_failure_is_named() -> None:
    mismatch = (
        "***** Testing Triton with toy on the L dataset, datatype float32 *****\n"
        "Triton - default: vs auto: pos: numeric mismatch: 614 of 58095 elements, max rel error 1.827e+00, "
        "LAPACK test ratio 3.674e-01 (threshold 30); worst offender index 9 (got 1.0)\n"
    )
    compile_error = (
        "***** Testing Triton with toy on the S dataset, datatype float32 *****\n"
        "triton.compiler.errors.CompilationError: at {pos}:\n    w = v\n    ^\nNameError('w is not defined')\n"
    )
    assert api_loop.failure_of({"outcome": "validation_failed", "error": mismatch}) == (
        "L: `pos` 614 of 58095 elements wrong, max rel error 1.827e+00"
    )
    # The source position differs between attempts; the failure is the same.
    first = api_loop.failure_of({"outcome": "error", "error": compile_error.format(pos="12:4")})
    assert first == "S: NameError: w is not defined"
    assert api_loop.failure_of({"outcome": "error", "error": compile_error.format(pos="80:9")}) == first
    assert api_loop.failure_of({"outcome": "ok"}) is None

    def attempt(i: int, outcome: str, error: str, code: str) -> dict[str, Any]:
        return {"iteration": i, "outcome": outcome, "medians": {}, "code": code, "hypothesis": "h", "error": error}

    done = [
        attempt(1, "validation_failed", mismatch, "a\n"),
        attempt(2, "error", compile_error.format(pos="3:1"), "b\n"),
        attempt(3, "validation_failed", mismatch, "c\n"),
        attempt(4, "validation_failed", mismatch, "b\n"),
    ]
    note = api_loop.repeat_note(done, None)
    assert "It failed exactly as attempts 1 and 3 did (L: `pos` 614 of 58095" in note
    assert "Its code is identical to attempt 2's." in note
    # Two failures with no readable cause are never called the same.
    vague = [attempt(1, "error", "Failed to execute", "a\n"), attempt(2, "error", "Failed to execute", "b\n")]
    assert api_loop.repeat_note(vague, None) == ""
    kernel = api_loop.Kernel("toy", "structured_grids", "toy", "toy_triton.py", has_ours=False)
    base = [{"role": "system", "content": api_smoke.system_message(ROOT)}, {"role": "user", "content": "U"}]
    user = api_loop.build_messages(base, kernel, done, 10)[1]["content"]
    assert "It failed exactly as attempts 1 and 3 did" in user
    assert "| 2 | error | - | - | - | S: NameError: w is not defined | h |" in user


def test_the_knowledge_base_follows_the_rules_without_its_comments() -> None:
    system = api_loop.campaign_system(api_smoke.system_message(ROOT), "L", "L")
    assert system.endswith(api_loop.KNOWLEDGE) and "<!--" not in system and "provenance" not in api_loop.KNOWLEDGE
    assert api_loop.KNOWLEDGE.startswith("# Knowledge base") and "## 3. Parallel granularity by dwarf" in system
    # Generic only: no kernel of the benchmark is named in it (the campaign is scored on the kernels it was mined from).
    kernels = {p.name for p in (ROOT / SC).glob("*/*") if p.is_dir() and (p / f"{p.name}.yaml").is_file()}
    words = set(api_loop.re.findall(r"\b\w+\b", api_loop.KNOWLEDGE.lower()))
    # Kernel names that are also everyday words or whole algorithm classes (the `.cg` cache modifier, "compute-bound",
    # factorizations and SpMV named as kinds of dense and sparse work, never as a hint for one kernel).
    generic = {"cg", "compute", "cholesky", "lu", "spmv"}
    assert not (kernels & words) - generic, sorted((kernels & words) - generic)


@pytest.mark.parametrize(
    ("log", "status", "reason"),
    [
        (
            "Triton - default: vs auto: T: numeric mismatch: 3 of 9 elements\nTriton - default - median: 0.688ms\n",
            "FAILED",
            "Triton - default: vs auto: T: numeric mismatch: 3 of 9 elements",
        ),
        (
            "Triton - default - default - validation: SUCCESS\nTriton - default - median: 1.0ms\n"
            "Triton - default: later call did not validate\n",
            "FAILED",
            "Triton - default: later call did not validate",
        ),
        (
            "Triton - default - default - validation: SUCCESS\nTriton - default - median: 1.0ms\n"
            "Triton - default - default - later-call validation: SUCCESS\n",
            "SUCCESS",
            "",
        ),
        ("Triton - default - median: 1.0ms\n", "UNVALIDATED", "Triton - default - median: 1.0ms"),
    ],
)
def test_parse_harness_reads_the_harness_wording(log: str, status: str, reason: str) -> None:
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "parse_harness.py"), "hotspot", "abc", "S", "float32"],
        input=log,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    row = json.loads(out.removeprefix("RESULT "))
    assert (row["status"], row["reason"]) == (status, reason)


# -- api_campaign -------------------------------------------------------------------------------------------------


def campaign(repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path, *args: str) -> int:
    common = ["--campaign", "c1", "--repo", str(repo), "--tools", str(tools), "--base", "main"]
    extra = ["--retry-wait", "0"]
    return int(api_campaign.main([args[0], *common, *(extra if args[0] == "run" else []), *args[1:]]))


def test_select_drops_blas_and_sparse_and_keeps_ours(
    repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    folder = tmp_path / "results" / "api-campaign" / "c1"
    lines = (folder / "kernels.txt").read_text().splitlines()
    assert lines == [
        "map_reduce ours ours",
        "structured_grids toy open",
        "structured_grids toy2 open",
        "structured_grids toy3 open",
    ]
    skipped = (folder / "skipped.txt").read_text()
    assert "mm  # BLAS" in skipped and "sp  # sparse" in skipped
    assert campaign(repo, tools, tmp_path, "select") == 2  # never overwritten without --force


def test_three_workers_share_four_kernels_with_at_most_three_jobs(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FAKE_GPU_SLEEP", "0.3")
    assert campaign(repo, tools, tmp_path, "select") == 0
    assert campaign(repo, tools, tmp_path, "run", "--iterations", "2", "--model", "m/x") == 0
    folder = tmp_path / "results" / "api-campaign" / "c1"
    calls = gpu_calls(state)
    assert int((state / "peak").read_text()) <= 3
    assert {c["slot"] for c in calls} <= {"c1-w1", "c1-w2", "c1-w3"}
    for kernel in ("ours", "toy", "toy2", "toy3"):
        assert len({c["slot"] for c in calls if c["kernel"] == kernel}) == 1  # a kernel stays in its slot
        assert (folder / kernel / "summary.json").exists()
    assert len(calls) == 4 * 3 + 1  # two iterations and a re-measurement each, plus our kernel's reference
    record = json.loads((folder / "campaign.json").read_text())
    assert record["model"] == "m/x" and record["iterations"] == 2 and len(record["base"]) == 40
    assert campaign(repo, tools, tmp_path, "run", "--iterations", "3", "--model", "m/x") == 2  # one setting each
    capsys.readouterr()
    assert campaign(repo, tools, tmp_path, "status") == 0
    assert "done: 4" in capsys.readouterr().out
    assert campaign(repo, tools, tmp_path, "summarize") == 0
    rows = (folder / "summary.csv").read_text().splitlines()
    assert len(rows) == 5 and rows[0].startswith("dwarf,kernel,dtype")
    assert any(r.startswith("map_reduce,ours,float32,True,done,ok ok") for r in rows)
    with (folder / "iterations.csv").open() as f:
        iterations = list(csv.DictReader(f))
    assert len(iterations) == 4 * 2
    toy = next(r for r in iterations if r["kernel"] == "toy" and r["iteration"] == "1")
    assert (toy["outcome"], toy["target_ms"], toy["prompt_tokens"], toy["reasoning_tokens"]) == (
        "ok",
        "1.0",
        "100",
        "20",
    )
    assert (toy["top_launch"], toy["dram_read_MB"], toy["gflop"], toy["bound"]) == (
        "toy_kernel",
        "300.0",
        "1.0",
        "DRAM",
    )
    assert toy["steps_s"] == "S=12 preset:L=20 ncu:L=15" and float(toy["gpu_job_s"]) >= 0
    (folder / "toy" / "log.md").unlink()  # summarize writes each log again from the saved results
    assert campaign(repo, tools, tmp_path, "summarize") == 0
    assert "## Iteration 2: ok" in (folder / "toy" / "log.md").read_text()


def test_more_workers_than_the_cluster_takes_jobs_are_refused(
    repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    with pytest.raises(SystemExit) as stop:
        campaign(repo, tools, tmp_path, "run", "--workers", "4", "--model", "m/x")
    assert stop.value.code == 2


def test_a_stop_file_ends_the_campaign_without_losing_work(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    folder = tmp_path / "results" / "api-campaign" / "c1"
    real = api_loop.Runner.iteration

    def iteration(self: Any, i: int, base: Any, done: Any) -> Any:  # noqa: ANN401
        record = real(self, i, base, done)
        (folder / "STOP").touch()
        return record

    api_loop.Runner.iteration = iteration  # type: ignore[method-assign]
    try:
        assert campaign(repo, tools, tmp_path, "run", "--iterations", "2", "--workers", "1", "--model", "m/x") == 3
    finally:
        api_loop.Runner.iteration = real  # type: ignore[method-assign]
    assert len(list(folder.glob("*/iter1/result.json"))) == 1 and not list(folder.glob("*/summary.json"))
    assert campaign(repo, tools, tmp_path, "run", "--iterations", "2", "--workers", "1", "--model", "m/x") == 0
    assert len(list(folder.glob("*/summary.json"))) == 4


def test_a_resumed_campaign_keeps_its_base_when_main_moves(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    common = ["--campaign", "c1", "--repo", str(repo), "--tools", str(tools)]
    run = ["run", *common, "--iterations", "1", "--model", "m/x", "--retry-wait", "0"]
    assert api_campaign.main(["select", *common[:6]]) == 0
    assert api_campaign.main([*run, "--base", "main"]) == 0
    folder = tmp_path / "results" / "api-campaign" / "c1"
    base = json.loads((folder / "campaign.json").read_text())["base"]
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "main moves on")
    assert api_campaign.main(run) == 0
    assert json.loads((folder / "campaign.json").read_text())["base"] == base
    assert api_campaign.main([*run, "--base", "main"]) == 2  # naming the moved main is a different setting


def test_a_campaign_refuses_to_start_on_old_cluster_tools(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    monkeypatch.setenv("FAKE_OLD_TOOLS", "1")
    assert campaign(repo, tools, tmp_path, "run", "--model", "m/x") == 2
    assert "deploy_tools.sh" in capsys.readouterr().err and not gpu_calls(state) and not llm.requests


def test_setup_failures_of_the_static_tests_are_not_the_kernels_fault(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    ssh = tools / "bin" / "ssh"
    ssh.write_text(SSH.replace('echo "2 passed in 0.5s"', 'echo "ERROR: file or directory not found"; exit 4'))
    assert run(config(repo, tools, tmp_path, iterations=1, infra_retries=2)) is None
    assert json.loads((tmp_path / "res/toy/state.json").read_text())["status"] == "infra_error"
    assert len(llm.requests) == 1  # no retry prompt blamed the model


def test_a_truncated_reply_is_asked_to_be_shorter(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = api_loop.llm_api.LLM.complete

    def complete(self: Any, messages: Any, **kw: Any) -> Any:  # noqa: ANN401
        reply = real(self, messages, **kw)
        if len(llm.requests) == 1:
            reply = dataclasses.replace(reply, text="## Hypothesis\nLong ...", finish_reason="length")
        return reply

    monkeypatch.setattr(api_loop.llm_api.LLM, "complete", complete)
    summary = run(config(repo, tools, tmp_path, iterations=1))
    assert summary["outcomes"] == ["ok"] and summary["truncated_replies"] == 1
    assert "cut off at the token limit" in llm.requests[1]["messages"][-1]["content"]


def test_three_infrastructure_stops_in_a_row_pause_the_campaign(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    write(tools / "sync.sh", "echo 'scp: connection closed'; exit 1\n")
    assert campaign(repo, tools, tmp_path, "select") == 0
    assert campaign(repo, tools, tmp_path, "run", "--model", "m/x", "--workers", "1") == 3
    folder = tmp_path / "results" / "api-campaign" / "c1"
    log = (folder / "campaign.log").read_text()
    assert "pausing: 3 kernels in a row" in log
    assert len(list(folder.glob("*/state.json"))) == 3  # the fourth kernel was never started


# -- the shared database (campaign_db.py) without a database --------------------------------------------------------


def test_rows_of_a_kernel_folder_hold_every_number_and_repeat_unchanged(
    repo: pathlib.Path, tools: pathlib.Path, state: pathlib.Path, llm: Server, tmp_path: pathlib.Path
) -> None:
    plan(state, toy=["ok 2.0", "val", "ok 1.0", "ok 1.5", "timeout", "ok 1.1"])
    cfg = config(repo, tools, tmp_path, runner="ana", tools_sha="abc")
    run(cfg)
    settings = {"campaign": "c1", "target": "L", "tools_sha": "old"}
    rows = campaign_db.rows_of(cfg.results / "toy", settings, runner="me", dwarf="structured_grids")
    assert rows == campaign_db.rows_of(cfg.results / "toy", settings, runner="me", dwarf="structured_grids")
    its = rows["iterations"]
    assert [r["outcome"] for r in its] == ["ok", "validation_failed", "ok", "ok", "timeout"]
    first = its[0]
    assert (first["target_ms"], first["s_ms"], first["roof_pct"], first["bound"]) == (2.0, 1.0, 61.0, "DRAM")
    assert (first["host"], first["gpu"], first["torch"], first["triton"]) == (
        "node01",
        "NVIDIA GeForce RTX 5060 Ti",
        "2.14.1+cu132",
        "3.8.0",
    )
    assert (first["runner"], first["tools_sha"], first["gflop"], first["launch_count"]) == ("ana", "abc", 1.0, 1)
    assert first["code"] and first["raw"]["iteration"] == 1 and first["llm_s"] is not None
    assert [(r["iteration"], r["name"], r["dram_pct"]) for r in rows["launches"]][0] == (1, "toy_kernel", 61.234)
    assert len(rows["launches"]) == 3  # one per profiled iteration (the ok ones)
    calls = rows["calls"]
    assert len(calls) == 5 and calls[0]["reply"] == GOOD and calls[0]["reasoning_tokens"] == 20
    assert calls[0]["system_hash"] and calls[0]["shared_hash"] and calls[0]["shared_hash"] == calls[1]["shared_hash"]
    assert calls[0]["rest_hash"] != calls[1]["rest_hash"] and calls[0]["reasoning"] is None
    assert rows["prompt_texts"] == []  # texts only on request
    texts = campaign_db.rows_of(cfg.results / "toy", settings, runner="me", texts=True)["prompt_texts"]
    assert {t["hash"] for t in texts} >= {calls[0]["system_hash"], calls[0]["shared_hash"]}
    assert [(m["label"], m["ms"], m["size"]) for m in rows["measurements"]] == [("report", 1.1, "L")]
    m = rows["measurements"][0]
    assert (m["n_reps"], m["median_ms"], m["ci_level"], m["driver"]) == (20, pytest.approx(1.1), 0.9586, "615.71.09")
    assert len(m["reps_ms"]) == 20 and m["ci_low_ms"] < m["median_ms"] < m["ci_high_ms"]
    assert (first["driver"], first["gpu_state"]["idle"]["power_limit_w"]) == ("615.71.09", 180.0)
    assert rows["kernels"][0]["comparison"] is None  # no reference: toy has no hand-guided file
    saved = cfg.results / "toy" / "report.json"  # a measurement saved before the timed runs were kept
    saved.write_text(json.dumps({k: v for k, v in json.loads(saved.read_text()).items() if k in ("sha", "size", "ms")}))
    again = campaign_db.rows_of(cfg.results / "toy", settings, runner="me")["measurements"][0]
    assert (again["n_reps"], again["median_ms"]) == (20, pytest.approx(1.1))
    kernel = rows["kernels"][0]
    assert (kernel["status"], kernel["best_ms"], kernel["dwarf"], kernel["runner"]) == (
        "done",
        1.0,
        "structured_grids",
        "me",
    )


def test_secrets_never_leave_in_error_text() -> None:
    text = 'connection to server at "ep-cool-1.eu-central-1.aws.neon.tech" (1.2.3.4) failed: postgresql://u:pw@h/db'
    clean = campaign_db.scrub(text)
    assert "neon.tech" not in clean and "pw@" not in clean and "<database>" in clean


class FakeDatabase(campaign_db.Database):
    """campaign_db.Database with its tables in a dict shared by every instance (one per person)."""

    tables: dict[str, Any] = {}

    def __init__(self, url: str, **kw: Any) -> None:  # noqa: ANN401
        super().__init__(url, **kw)
        self.down = False

    def recorded(self, campaign: str) -> Any:  # noqa: ANN401
        kernels = sorted(self.tables["kernels"].values(), key=lambda k: k["position"])
        return self.tables["campaigns"].get(campaign), [(k["dwarf"], k["kernel"]) for k in kernels]

    def join(self, settings: Any, kernels: Any) -> Any:  # noqa: ANN401
        known = self.tables["campaigns"].setdefault(settings["campaign"], dict(settings))
        diff = [k for k in campaign_db.SHARED_SETTINGS if known.get(k) != settings.get(k)]
        if diff:
            raise campaign_db.DatabaseError(f"other settings: {diff}")
        for n, (dwarf, kernel) in enumerate(kernels):
            held = self.tables["held"].get(kernel)
            self.tables["kernels"].setdefault(
                kernel,
                {
                    "kernel": kernel,
                    "dwarf": dwarf,
                    "position": n,
                    "status": "running" if held else "pending",
                    "runner": held,
                },
            )
        return known

    def claim(self, campaign: str, busy: Any = (), own_only: bool = False) -> Any:  # noqa: ANN401
        if self.tables.get("claims_down"):
            raise campaign_db.DatabaseError("server closed the connection")
        free = [
            k
            for k in self.tables["kernels"].values()
            if k["kernel"] not in busy
            and (k["status"] == "pending" or (k["status"] in ("running", "infra_error") and k["runner"] == self.runner))
            and not (own_only and k["status"] == "pending")
        ]
        free.sort(key=lambda k: (k["status"] == "pending", k["position"]))
        if not free:
            return None
        free[0].update(status="running", runner=self.runner)
        return free[0]["kernel"]

    def release(self, campaign: str) -> Any:  # noqa: ANN401
        mine = [k for k in self.tables["kernels"].values() if k["runner"] == self.runner and k["status"] != "done"]
        for k in mine:
            k.update(status="pending", runner=None)
        return sorted(k["kernel"] for k in mine)

    def progress(self, campaign: str) -> Any:  # noqa: ANN401
        counts: dict[str, int] = {}
        for k in self.tables["kernels"].values():
            counts[k["status"]] = counts.get(k["status"], 0) + 1
        return counts

    def upload(self, kdir: pathlib.Path, settings: Any, dwarf: str = "", *, backfill: bool = False) -> bool:  # noqa: ANN401
        if self.tables.get("uploads_down"):
            raise campaign_db.DatabaseError("could not connect to postgresql://u:pw@ep-x.neon.tech/db")
        rows = campaign_db.rows_of(kdir, settings, runner=self.runner, dwarf=dwarf, texts=self.texts)
        self.tables["kernels"][kdir.name].update(status=rows["kernels"][0]["status"], runner=self.runner)
        for r in rows["iterations"]:
            self.tables["iterations"][(r["kernel"], r["iteration"])] = r
        return True


@pytest.fixture
def shared(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    tables: dict[str, Any] = {"campaigns": {}, "kernels": {}, "iterations": {}, "held": {}}
    monkeypatch.setattr(FakeDatabase, "tables", tables)
    monkeypatch.setattr(api_campaign.campaign_db, "Database", FakeDatabase)
    monkeypatch.setattr(api_campaign.campaign_db, "database_url", lambda environ=None: "postgresql://u:pw@h/db")
    monkeypatch.setattr(api_campaign, "CLAIM_WAITS", (0.0, 0.0))
    return tables


def test_two_people_share_one_campaign_through_the_database_and_run_each_kernel_once(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shared: dict[str, Any],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    shared["held"]["toy2"] = "carol"  # someone else is on toy2
    monkeypatch.setenv("CAMPAIGN_RUNNER", "ana")
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "1", "--model", "m/x") == 3
    ana = tmp_path / "results" / "api-campaign" / "c1"
    assert not (ana / "toy2").exists()
    assert {k: v["status"] for k, v in shared["kernels"].items()} == {
        "ours": "done",
        "toy": "done",
        "toy2": "running",
        "toy3": "done",
    }
    assert shared["iterations"][("toy", 1)]["runner"] == "ana"
    monkeypatch.setenv("CAMPAIGN_RUNNER", "carol")
    capsys.readouterr()
    assert campaign(repo, tools, tmp_path, "release") == 0
    assert "released 1 kernels of carol: toy2" in capsys.readouterr().out
    monkeypatch.setenv("CAMPAIGN_RUNNER", "bo")
    bo = tmp_path / "bo"
    base = ["--results", str(bo), "--model", "m/x"]
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "2", *base) == 2  # one setting each
    assert campaign(repo, tools, tmp_path, "run", "--db", "--results", str(bo)) == 0  # joining needs no settings
    folder = bo / "c1"
    assert api_campaign.read_kernels(folder) == ["ours", "toy", "toy2", "toy3"]  # taken from the database
    assert (folder / "toy2" / "summary.json").exists() and not (folder / "toy").exists()
    assert shared["kernels"]["toy2"]["status"] == "done" and shared["iterations"][("toy2", 1)]["runner"] == "bo"
    monkeypatch.setattr(api_campaign, "prompt_hash", lambda *_: "another")
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "1", *base) == 2


def test_database_outages_never_stop_the_work_and_no_kernel_runs_unclaimed(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shared: dict[str, Any],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    shared["uploads_down"] = True
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "1", "--workers", "1", "--model", "m/x") == 3
    folder = tmp_path / "results" / "api-campaign" / "c1"
    assert all((folder / k / "summary.json").exists() for k in ("ours", "toy", "toy2", "toy3"))
    log = (folder / "campaign.log").read_text()
    assert "database upload failed" in log and "neon.tech" not in log and "pw@" not in log
    assert shared["iterations"] == {}
    shared["uploads_down"] = False  # the next run catches up without running anything again
    jobs = len(gpu_calls(state))
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "1", "--model", "m/x") == 0
    assert len(gpu_calls(state)) == jobs and len(shared["iterations"]) == 4
    shared["kernels"].clear()
    shared["claims_down"] = True
    other = ["--results", str(tmp_path / "other"), "--model", "m/x", "--iterations", "1"]
    (tmp_path / "other" / "c1").mkdir(parents=True)
    (tmp_path / "other" / "c1" / "kernels.txt").write_text("structured_grids toy open\n")
    shared["campaigns"].clear()
    assert campaign(repo, tools, tmp_path, "run", "--db", *other) == 3
    assert not (tmp_path / "other" / "c1" / "toy").exists()
    assert "no claim after several tries" in (tmp_path / "other" / "c1" / "campaign.log").read_text()


def test_check_says_what_works_and_how_to_fix_what_does_not(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    shared: dict[str, Any],
) -> None:
    monkeypatch.setenv("CAMPAIGN_RUNNER", "ana")
    assert campaign(repo, tools, tmp_path, "check", "--model", "m/x") == 0
    out = capsys.readouterr().out
    assert "OK   Neon: connected; campaign c1 is not in the database yet" in out and "you run as ana" in out
    assert "OK   LLM platform: " in out and "m/x available" in out
    assert "OK   Cluster: ssh fake-cluster works, account dphpc, tools current" in out
    assert campaign(repo, tools, tmp_path, "select") == 0
    assert campaign(repo, tools, tmp_path, "run", "--db", "--iterations", "1", "--model", "m/x") == 0
    capsys.readouterr()
    assert campaign(repo, tools, tmp_path, "check") == 0  # the campaign's own model, from the database
    assert "campaign c1: 4 kernels, done 4" in capsys.readouterr().out

    monkeypatch.setattr(api_campaign.campaign_db, "database_url", lambda environ=None: None)
    monkeypatch.setenv("FAKE_NO_ACCOUNT", "1")
    assert campaign(repo, tools, tmp_path, "check", "--model", "m/z") == 1
    out = capsys.readouterr().out
    assert "FAIL Neon: no CAMPAIGN_DATABASE_URL in keys.env" in out
    assert "FAIL LLM platform: the key works but cannot use m/z (2 models)" in out
    assert "FAIL Cluster: your cluster user has no Slurm account dphpc (has: other)" in out
    (state / "ssh_down_once").touch()
    monkeypatch.setenv("FAKE_OLD_TOOLS", "1")
    assert campaign(repo, tools, tmp_path, "check", "--model", "m/x") == 1
    assert "FAIL Cluster: ssh fake-cluster failed (connection refused)" in capsys.readouterr().out
    monkeypatch.delenv("FAKE_NO_ACCOUNT")
    assert campaign(repo, tools, tmp_path, "check", "--model", "m/x") == 1
    assert "FAIL Cluster: " in (out := capsys.readouterr().out) and "run deploy_tools.sh" in out


def test_one_kernel_at_a_time_with_a_version_tag(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shared: dict[str, Any],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    run = ["run", "--db", "--iterations", "1", "--model", "m/x", "--max-kernels", "1"]
    assert campaign(repo, tools, tmp_path, *run) == 3  # one kernel done, three left
    assert {k: v["status"] for k, v in shared["kernels"].items()} == {
        "ours": "done",
        "toy": "pending",
        "toy2": "pending",
        "toy3": "pending",
    }
    assert shared["campaigns"]["c1"]["version"] == "v1" and shared["iterations"][("ours", 1)]["version"] == "v1"
    folder = tmp_path / "results" / "api-campaign" / "c1"
    log = (folder / "campaign.log").read_text()
    assert "queue of c1 (v1): pending 4" in log and "ours: marked running in the database" in log
    assert campaign(repo, tools, tmp_path, "run", "--db", "--version", "v2") == 2  # a campaign keeps its version
    assert campaign(repo, tools, tmp_path, "run", "--db") == 0  # the rest, as v1
    assert json.loads((folder / "campaign.json").read_text())["version"] == "v1"


def test_a_campaign_keeps_its_independent_mode_and_older_records_resume(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    shared: dict[str, Any],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    one = ["run", "--db", "--max-kernels", "1"]
    assert campaign(repo, tools, tmp_path, *one, "--independent", "--iterations", "2", "--model", "m/x") == 3
    assert shared["campaigns"]["c1"]["independent"] is True
    assert campaign(repo, tools, tmp_path, *one) == 3  # resumed without the flag: still independent
    assert len(llm.requests) == 4 and not any("Your earlier attempts" in llm.user(i) for i in range(4))
    # A record from before the flag has no such key: it resumes as a sequential campaign and refuses the flag.
    record = tmp_path / "results" / "api-campaign" / "c1" / "campaign.json"
    for known in (shared["campaigns"]["c1"], old := json.loads(record.read_text())):
        del known["independent"]
    record.write_text(json.dumps(old))
    assert campaign(repo, tools, tmp_path, *one, "--independent") == 2
    assert campaign(repo, tools, tmp_path, *one) == 3
    assert "Your earlier attempts" not in llm.user(4) and "Your earlier attempts" in llm.user(5)


def test_a_campaign_keeps_its_ablation_and_other_tools_refuse_it(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    shared: dict[str, Any],
) -> None:
    hashes = {api_campaign.prompt_hash({k: True}) for k in ("no_profile", "no_knowledge", "errors_only", "independent")}
    assert len(hashes) == 4 and api_campaign.prompt_hash() == api_campaign.prompt_hash({"independent": True})
    assert campaign(repo, tools, tmp_path, "select") == 0
    one = ["run", "--db", "--max-kernels", "1"]
    assert campaign(repo, tools, tmp_path, *one, "--independent", "--no-profile", "--model", "m/x") == 2
    assert campaign(repo, tools, tmp_path, *one, "--errors-only", "--no-profile", "--model", "m/x") == 2
    assert campaign(repo, tools, tmp_path, *one, "--no-knowledge", "--iterations", "1", "--model", "m/x") == 3
    recorded = shared["campaigns"]["c1"]
    assert recorded["no_knowledge"] is True and recorded["prompt_hash"] != api_campaign.prompt_hash()
    assert campaign(repo, tools, tmp_path, *one) == 3  # resumed without the flag: still without the knowledge base
    assert len(llm.requests) == 2
    assert not any(api_loop.KNOWLEDGE in r["messages"][0]["content"] for r in llm.requests)
    assert campaign(repo, tools, tmp_path, *one, "--no-profile") == 2  # a campaign keeps one setting


def test_finishing_completes_the_kernels_in_hand_and_takes_no_new_one(
    repo: pathlib.Path,
    tools: pathlib.Path,
    state: pathlib.Path,
    llm: Server,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    shared: dict[str, Any],
) -> None:
    assert campaign(repo, tools, tmp_path, "select") == 0
    folder = tmp_path / "results" / "api-campaign" / "c1"
    run = ["run", "--db", "--iterations", "2", "--workers", "1", "--model", "m/x"]
    real = api_loop.Runner.iteration

    def touching(name: str) -> Any:  # noqa: ANN401
        def iteration(self: Any, i: int, base: Any, done: Any) -> Any:  # noqa: ANN401
            record = real(self, i, base, done)
            (folder / name).touch()
            return record

        return iteration

    monkeypatch.setattr(api_loop.Runner, "iteration", touching("STOP"))
    assert campaign(repo, tools, tmp_path, *run) == 3  # paused after ours' first iteration
    monkeypatch.setattr(api_loop.Runner, "iteration", real)
    assert campaign(repo, tools, tmp_path, *run, "--finish") == 3  # ours finished, nothing new taken
    statuses = {k: v["status"] for k, v in shared["kernels"].items()}
    assert statuses == {"ours": "done", "toy": "pending", "toy2": "pending", "toy3": "pending"}
    monkeypatch.setattr(api_loop.Runner, "iteration", touching("FINISH"))
    assert campaign(repo, tools, tmp_path, *run) == 3  # FINISH mid-run: toy runs both iterations, then it ends
    assert (folder / "toy" / "summary.json").exists() and not (folder / "toy2").exists()
    assert shared["kernels"]["toy2"]["status"] == "pending"
    assert "finishing: no new kernels" in (folder / "campaign.log").read_text()


def test_the_prompt_names_the_precision_the_kernel_runs_at(
    repo: pathlib.Path, tools: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """fp32-if-allowed, as the harness resolves it: a manifest without allowed_precisions runs at float32."""
    assert api_loop.run_dtype("name: x\n")[0] == "float32"
    assert api_loop.run_dtype("allowed_precisions: [fp64, fp32]\n")[0] == "float32"
    assert api_loop.run_dtype("allowed_precisions:\n- fp64\n# a note\nnext: 1\n") == (
        "float64",
        "its manifest's `allowed_precisions` are fp64, without fp32",
    )
    assert api_loop.allowed_precisions("allowed_precisions:\n  - fp64\n  - fp32\n") == ("fp64", "fp32")
    user = api_loop.campaign_prompt(config(repo, tools, tmp_path).base_tree(), "toy")[1]["content"]
    assert "Validate at float64" not in user and "-d float64" not in user
    assert "This campaign validates and times every kernel at `fp32-if-allowed`" in user
    assert "Precision: this run validates and times this kernel at **float32**" in user
    assert user.index("Precision: this run") < user.index("## The kernel: manifest")
    with pytest.raises(ValueError, match="Precision"):
        api_loop.campaign_authoring("# Authoring\n\n## Check and time it\n\nx\n")


def test_every_benchmark_manifest_resolves_like_the_harness() -> None:
    """api_loop.run_dtype against hpcagent_bench.spec.kernel_datatype on the real manifests."""
    spec = pytest.importorskip("hpcagent_bench.spec")
    for manifest in sorted((ROOT / SC).glob("*/*/*.yaml")):
        if manifest.stem != manifest.parent.name:
            continue
        want = spec.kernel_datatype(manifest.stem, "fp32-if-allowed")
        assert api_loop.run_dtype(manifest.read_text())[0] == want, manifest.stem
