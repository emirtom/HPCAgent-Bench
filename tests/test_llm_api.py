# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""helpers/scripts/triton_pipeline/llm_api.py against a scripted OpenAI-compatible server (no network, no key)."""

import http.server
import importlib.util
import json
import pathlib
import sys
import threading
import time
import tomllib
from collections.abc import Iterator
from typing import Any

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "helpers" / "scripts" / "triton_pipeline" / "llm_api.py"
spec = importlib.util.spec_from_file_location("llm_api", SCRIPT)
assert spec is not None and spec.loader is not None
llm_api = importlib.util.module_from_spec(spec)
sys.modules["llm_api"] = llm_api
spec.loader.exec_module(llm_api)


def completion(content: str, finish: str = "stop") -> dict[str, Any]:
    return {
        "model": "served-name",
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


class Server:
    """Answers /models and replays ``script`` on /chat/completions (a dict, or an HTTP status to fail with)."""

    def __init__(self, script: list[Any]) -> None:
        self.script = script
        self.requests: list[dict[str, Any]] = []
        self.headers: list[str] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def answer(self, body: dict[str, Any], status: int = 200) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                outer.headers.append(self.headers.get("Authorization", ""))
                self.answer({"data": [{"id": "SwissAI-Research/b"}, {"id": "CSCS-Inference/a"}]})

            def do_POST(self) -> None:
                outer.headers.append(self.headers.get("Authorization", ""))
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                step = outer.script.pop(0)
                if isinstance(step, int):
                    self.answer({"error": "busy"}, step)
                elif isinstance(step, list):  # server-sent events; a float in the list is a pause in seconds
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for event in step:
                        if isinstance(event, float):
                            time.sleep(event)
                            continue
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self.answer(step)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"


@pytest.fixture
def serve() -> Iterator[Any]:
    servers: list[Server] = []

    def start(script: list[Any]) -> Server:
        servers.append(Server(script))
        return servers[-1]

    yield start
    for server in servers:
        server.httpd.shutdown()


def llm(server: Server, log: pathlib.Path | None = None, retries: int = 0) -> Any:  # noqa: ANN401
    return llm_api.LLM(llm_api.Provider("test", server.url, "KEY"), "m", "secret", log=log, retries=retries)


def test_models_sorted_with_bearer_key(serve: Any) -> None:  # noqa: ANN401
    server = serve([])
    assert llm(server).models() == ["CSCS-Inference/a", "SwissAI-Research/b"]
    assert server.headers == ["Bearer secret"]


def test_complete_sends_only_set_sampling_and_logs_every_call(serve: Any, tmp_path: pathlib.Path) -> None:  # noqa: ANN401
    server = serve([completion("hi"), completion("cut", "length")])
    log = tmp_path / "calls.jsonl"
    client = llm(server, log)
    first = client.complete([{"role": "user", "content": "x"}], temperature=0.7, seed=3, tag="side-a-1")
    second = client.complete([{"role": "user", "content": "y"}], max_tokens=10)
    assert (first.text, first.finish_reason, second.finish_reason) == ("hi", "stop", "length")
    assert server.requests[0] == {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "temperature": 0.7,
        "seed": 3,
    }
    assert server.requests[1]["max_tokens"] == 10 and "temperature" not in server.requests[1]
    assert (client.usage.calls, client.usage.prompt_tokens, client.usage.completion_tokens) == (2, 20, 10)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["tag"] for r in records] == ["side-a-1", ""]
    assert records[0]["sampling"] == {"temperature": 0.7, "seed": 3} and records[0]["served_model"] == "served-name"
    assert records[0]["messages"] == [{"role": "user", "content": "x"}] and records[0]["text"] == "hi"
    assert records[0]["provider"] == "test" and records[0]["model"] == "m" and records[0]["prompt_tokens"] == 10


def test_transient_errors_are_retried_and_others_raise(serve: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN401
    monkeypatch.setattr(llm_api.time, "sleep", lambda _: None)
    server = serve([429, 503, completion("ok"), 401])
    client = llm(server, retries=2)
    assert client.complete([{"role": "user", "content": "x"}]).text == "ok"
    with pytest.raises(llm_api.LLMError, match="401"):
        client.complete([{"role": "user", "content": "x"}])


def test_a_streamed_reply_arrives_in_pieces_and_is_logged_whole(serve: Any, tmp_path: pathlib.Path) -> None:  # noqa: ANN401
    events = [
        {"model": "served-name", "choices": [{"delta": {"reasoning_content": "think "}}]},
        {"choices": [{"delta": {"reasoning": "think ", "reasoning_content": "more"}}]},
        {"choices": [{"delta": {"content": "```python\nx = 1\n"}}]},
        {"choices": [{"delta": {"content": "```"}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 9}},
    ]
    server = serve([events])
    log = tmp_path / "calls.jsonl"
    pieces: list[str] = []
    reply = llm(server, log).complete([{"role": "user", "content": "x"}], max_tokens=5, stream=pieces.append)
    assert pieces == ["think ", "more", "```python\nx = 1\n", "```"]
    assert (reply.text, reply.reasoning, reply.finish_reason) == ("```python\nx = 1\n```", "think more", "length")
    assert (reply.prompt_tokens, reply.completion_tokens) == (7, 9)
    assert server.requests[0]["stream"] is True and server.requests[0]["stream_options"] == {"include_usage": True}
    record = json.loads(log.read_text())
    assert (
        record["text"] == reply.text and record["reasoning"] == "think more" and record["served_model"] == "served-name"
    )


def test_a_silent_stream_fails_instead_of_hanging(serve: Any) -> None:  # noqa: ANN401
    server = serve([[{"choices": [{"delta": {"content": "a"}}]}, 2.0]])
    client = llm(server)
    client.idle_s = 0.3
    started = time.monotonic()
    with pytest.raises(llm_api.LLMError, match="stream broke after 1 pieces"):
        client.complete([{"role": "user", "content": "x"}], stream=lambda _: None)
    assert time.monotonic() - started < 1.5


def test_a_stream_that_stops_without_a_finish_reason_fails(serve: Any) -> None:  # noqa: ANN401
    server = serve([[{"choices": [{"delta": {"reasoning_content": "still thinking"}}]}]])
    with pytest.raises(llm_api.LLMError, match="without a finish reason after 1 pieces"):
        llm(server).complete([{"role": "user", "content": "x"}], stream=lambda _: None)


def test_last_code_block() -> None:
    reply = "Hypothesis: h\n```python\nold = 1\n```\ntext\n```python\nx = 2\n```\n"
    assert llm_api.last_code_block(reply) == "x = 2\n"
    assert llm_api.last_code_block("```\nplain = 3\n```") == "plain = 3\n"
    assert llm_api.last_code_block("no code") is None


def test_check_command(serve: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: ANN401
    monkeypatch.setenv("TEST_KEY", "k")
    good = serve([completion("Change: c\n```python\ndef square(x):\n    return x * x\n```")])
    argv = ["check", "--base-url", good.url, "--api-key-env", "TEST_KEY", "--model", "m"]
    assert llm_api.main(argv) == 0
    assert "code block: yes; it runs: yes" in capsys.readouterr().out
    bad = serve([completion("def square(x): return x")])
    argv[2] = bad.url
    assert llm_api.main(argv) == 1
    assert "code block: NO" in capsys.readouterr().out
    monkeypatch.delenv("TEST_KEY")
    assert llm_api.main(argv) == 2
    assert "export TEST_KEY" in capsys.readouterr().out


def test_connect_resolves_provider_and_model() -> None:
    default, providers = llm_api.load_providers()
    listed = tomllib.loads(SCRIPT.with_name("providers.toml").read_text())["providers"]["swissai"]["base_url"]
    assert default == "swissai" and providers["swissai"].base_url == listed
    env = {"SWISSAI_RESEARCH_API_KEY": "k", "ANTHROPIC_API_KEY": "a"}
    assert llm_api.connect("x", environ=env).provider.name == "swissai"
    picked = llm_api.connect(environ={**env, "PIPELINE_AGENT_PROVIDER": "anthropic", "PIPELINE_AGENT_MODEL": "c"})
    assert (picked.provider.name, picked.model, picked.key) == ("anthropic", "c", "a")
    custom = llm_api.connect("m", base_url="http://h/v1/", api_key_env="K", environ={"K": "z"})
    assert (custom.provider.base_url, custom.key) == ("http://h/v1", "z")
    with pytest.raises(llm_api.LLMError, match="unknown provider"):
        llm_api.connect("m", "nope", environ=env)
    with pytest.raises(llm_api.LLMError, match="name a model"):
        llm_api.connect(environ=env)
    with pytest.raises(llm_api.LLMError, match="SWISSAI_RESEARCH_API_KEY"):
        llm_api.connect("m", environ={}, keys_file=None)


def test_a_key_can_come_from_keys_env(tmp_path: pathlib.Path) -> None:
    keys = tmp_path / "keys.env"
    keys.write_text("# a comment\nexport SWISSAI_RESEARCH_API_KEY='from-file'\nOTHER = \"x\"\n\n")
    assert llm_api.connect("m", environ={}, keys_file=keys).key == "from-file"
    exported = {"SWISSAI_RESEARCH_API_KEY": "from-shell"}
    assert llm_api.connect("m", environ=exported, keys_file=keys).key == "from-shell"  # the shell wins
    assert llm_api.with_keys({}, keys)["OTHER"] == "x"
    with pytest.raises(llm_api.LLMError, match="keys.env"):
        llm_api.connect("m", environ={}, keys_file=tmp_path / "missing.env")
