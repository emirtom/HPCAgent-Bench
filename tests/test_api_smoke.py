# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/triton_pipeline/api_smoke.py on a scratch repo, a scripted LLM server and stand-in pipeline tools.

No network, no key, no cluster: site.sh, sync.sh, gpu.sh and ssh are replaced by small scripts.
"""

import http.server
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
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

KERNEL_CODE = "import triton\n\n\ndef kernel(A, x, out):\n    pass\n"


def serve(replies: list[str], requests: list[dict[str, Any]]) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            text = replies.pop(0)
            finish = os.environ.get("FAKE_FINISH", "stop")
            if requests[-1].get("stream"):  # the reply in two pieces, then the usage, as server-sent events
                events = [
                    {"model": "served", "choices": [{"delta": {"content": text[:5]}}]},
                    {"choices": [{"delta": {"content": text[5:]}, "finish_reason": finish}]},
                    {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 50}},
                ]
                data = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
                kind = "text/event-stream"
            else:
                body = {
                    "model": "served",
                    "choices": [{"message": {"content": text}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                }
                data = json.dumps(body).encode()
                kind = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, capture_output=True).stdout


def write(path: pathlib.Path, text: str, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mode is not None:
        path.chmod(mode)


@pytest.fixture
def repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """A scratch main checkout with the files the prompt reads and one open kernel, toy."""
    main = tmp_path / "main"
    sc = main / api_smoke.SC
    write(main / api_smoke.AGENT, (ROOT / api_smoke.AGENT).read_text())
    write(main / api_smoke.AUTHORING, "# Authoring Triton kernels\nENTRY POINT RULES\n")
    write(main / api_smoke.HELPERS, "def powers_of_2(): ...\n")
    write(main / api_smoke.PILOT, "# THE PILOT\n")
    write(sc / "dense_linear_algebra/toy/toy.yaml", "name: Toy\nparameters: {S: {N: 4}}\n")
    write(sc / "dense_linear_algebra/toy/toy.py", "def initialize(N): ...\n")
    write(sc / "dense_linear_algebra/toy/toy_numpy.py", "def kernel(A, x, out):\n    out[:] = (A @ x) @ A\n")
    write(sc / "dense_linear_algebra/done/done.yaml", "name: Done\n")
    write(sc / "dense_linear_algebra/done/done_numpy.py", "def kernel(a): ...\n")
    write(sc / "dense_linear_algebra/done/done_triton.py", "# ours\n")
    git(main, "init", "-q", "-b", "main")
    git(main, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(main, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    return main


@pytest.fixture
def tools(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Stand-ins for site.sh, sync.sh, gpu.sh and ssh. FAKE_STATIC and FAKE_STATUS steer the outcome."""
    d = tmp_path / "tools"
    calls = tmp_path / "calls.txt"
    write(
        d / "site.sh",
        "export PIPELINE_SSH=fake-cluster PIPELINE_BATCHES=/scratch/batches PIPELINE_TOOLS=/scratch/tools"
        " PIPELINE_LEDGER=/scratch/ledger\n",
    )
    write(d / "sync.sh", f'echo "sync $*" >>{calls}\necho "SYNCED /scratch/batches/$2 $3"\n')
    write(
        d / "gpu.sh",
        f'echo "gpu $*" >>{calls}\n'
        "for p in S M; do\n"
        '  echo "RESULT {\\"kind\\": \\"harness\\", \\"preset\\": \\"$p\\", \\"dtype\\": \\"float32\\", '
        '\\"status\\": \\"${FAKE_STATUS:-SUCCESS}\\", \\"median_ms\\": 1.5, \\"reason\\": \\"\\"}"\n'
        "done\n",
    )
    write(
        d / "bin" / "ssh", f'#!/bin/bash\necho "ssh $*" >>{calls}\necho "${{FAKE_STATIC:-2 passed in 0.5s}}"\n', 0o755
    )
    monkeypatch.setenv("PATH", f"{d / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "t")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "t@t")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "t")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "t@t")
    monkeypatch.setenv("FAKE_KEY", "secret")
    return d


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[list[str], list[dict[str, Any]]]]:
    """Point llm_api.connect at a scripted server: append replies, read back the requests."""
    replies: list[str] = []
    requests: list[dict[str, Any]] = []
    httpd = serve(replies, requests)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    real = api_smoke.llm_api.connect

    def connect(*, model: str | None, log: pathlib.Path, **_: object) -> object:
        return real(base_url=url, api_key_env="FAKE_KEY", model=model, log=log)

    monkeypatch.setattr(api_smoke.llm_api, "connect", connect)
    yield replies, requests
    httpd.shutdown()


def smoke(repo: pathlib.Path, tools: pathlib.Path, *extra: str) -> int:
    return int(
        api_smoke.main(
            ["--repo", str(repo), "--tools", str(tools), "--base", "main", "--batch", "b1", "--model", "m/x", *extra]
        )
    )


def summary(repo: pathlib.Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in (repo.parent / "worktrees" / "b1.calls.jsonl").read_text().splitlines()]
    last: dict[str, Any] = [r for r in rows if r["tag"] == "summary"][-1]
    return last


def test_rules_come_from_the_agent_file() -> None:
    text = api_smoke.rules((ROOT / api_smoke.AGENT).read_text())
    for start in (*api_smoke.RULE_PARAGRAPHS, api_smoke.RULE_SECTION):
        assert start in text
    assert "## Tools" not in text and "sync.sh" not in text  # nothing about the cluster
    with pytest.raises(api_smoke.SmokeError, match="Triton pitfall"):
        api_smoke.rules((ROOT / api_smoke.AGENT).read_text().replace("Triton pitfall", "A pitfall"))


def test_the_prompt_carries_everything_the_kernel_needs(repo: pathlib.Path) -> None:
    system, user = api_smoke.build_prompt(repo, "toy")
    assert "NO STATE BETWEEN CALLS" in system["content"] and "RTX 5060 Ti" in system["content"]
    for part in ("toy_triton.py", "ENTRY POINT RULES", "powers_of_2", "THE PILOT", "name: Toy", "def initialize"):
        assert part in user["content"]
    assert "out[:] = (A @ x) @ A" in user["content"]


def test_a_validated_kernel_goes_through_the_whole_path(
    repo: pathlib.Path, tools: pathlib.Path, llm: tuple[list[str], list[dict[str, Any]]]
) -> None:
    replies, requests = llm
    replies.append(f"Here it is.\n```python\n{KERNEL_CODE}```\n")
    extra = '{"chat_template_kwargs": {"enable_thinking": false}}'
    assert (
        smoke(
            repo,
            tools,
            "--kernel",
            "toy",
            "--temperature",
            "0.2",
            "--seed",
            "3",
            "--flops",
            "4*N**2",
            "--extra",
            extra,
            "--steps",
            "S",
            "preset:M",
            "ncu:M",
        )
        == 0
    )
    wt = repo.parent / "worktrees" / "b1"
    assert (wt / api_smoke.SC / "dense_linear_algebra/toy/toy_triton.py").read_text() == KERNEL_CODE
    assert git(wt, "log", "-1", "--format=%s").strip() == "Add a Triton baseline for toy."
    assert git(wt, "status", "--porcelain") == ""
    assert git(wt, "branch", "--show-current").strip() == "triton-b1"
    sha = git(wt, "rev-parse", "HEAD").strip()
    calls = (tools.parent / "calls.txt").read_text().splitlines()
    assert calls[0] == f"sync {wt} b1 {sha}"
    assert calls[1].startswith("ssh -o BatchMode=yes fake-cluster cd /scratch/batches/b1 && ")
    assert "test_triton_module_state.py" in calls[1] and "test_triton_library_rule.py" in calls[1]
    assert calls[2] == f"gpu -t 5 b1 {sha} toy S preset:M ncu:M"
    assert "/scratch/tools/roofline.py report /scratch/ledger/toy.jsonl toy --preset M --flops '4*N**2'" in calls[3]
    assert requests[0]["temperature"] == 0.2 and requests[0]["seed"] == 3 and requests[0]["max_tokens"] == 32000
    assert requests[0]["stream"] is True
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    row = summary(repo)
    assert row["outcome"].startswith("OK") and row["sha"] == sha and row["static_tests"] == "passed"
    assert [r["status"] for r in row["results"]] == ["SUCCESS", "SUCCESS"]
    assert row["completion_tokens"] == 50 and row["finish_reason"] == "stop"
    assert "passed" in row["roofline"]  # the stand-in ssh echoes its canned line


def test_an_existing_triton_file_is_never_overwritten(
    repo: pathlib.Path, tools: pathlib.Path, llm: tuple[list[str], list[dict[str, Any]]]
) -> None:
    assert smoke(repo, tools, "--kernel", "done") == 2
    assert llm[1] == []  # no call was made
    assert "already exists" in summary(repo)["outcome"]


@pytest.mark.parametrize(
    ("reply", "env", "outcome"),
    [
        ("I cannot do that.", {}, "no ```python block"),
        (f"```python\n{KERNEL_CODE}```\nnow the final", {"FAKE_FINISH": "length"}, "hit --max-tokens 32000"),
        (f"```python\n{KERNEL_CODE}```", {"FAKE_STATIC": "1 failed, 1 passed"}, "static test"),
        (f"```python\n{KERNEL_CODE}```", {"FAKE_STATUS": "FAILED"}, "did not validate"),
    ],
)
def test_a_bad_kernel_fails_without_a_retry(
    repo: pathlib.Path,
    tools: pathlib.Path,
    llm: tuple[list[str], list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
    env: dict[str, str],
    outcome: str,
) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    llm[0].append(reply)
    assert smoke(repo, tools, "--kernel", "toy") == 1
    assert len(llm[1]) == 1
    assert outcome in summary(repo)["outcome"]


@pytest.mark.parametrize(
    ("kernel", "initializer"),
    [("dwt2d_daubechies", "daubechies_dwt2d.py"), ("mandelbrot_escape_count", "mandelbrot1.py"), ("jacobi_2d", None)],
)
def test_the_initializer_is_found_by_its_module_name(kernel: str, initializer: str | None) -> None:
    fields = api_smoke.prompt_fields(ROOT, kernel)
    kdir = ROOT / fields["kdir"]
    expected = (kdir / (initializer or f"{kernel}.py")).read_text().strip()
    assert fields["init"] == expected


def test_a_kernel_without_initializer_says_the_harness_fills_its_arguments() -> None:
    fields = api_smoke.prompt_fields(ROOT, "particle_drift_kick")
    assert "no initializer" in fields["init"] and fields["module"] == "particle_drift_kick"
