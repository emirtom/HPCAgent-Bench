# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The provider layer between the Triton pipeline and an LLM: one call, any OpenAI-compatible provider, any model.

The pipeline builds the prompt and decides what to do with the answer; this module only sends the messages and
returns the reply, and logs every call (prompt, reply, provider, model, sampling, tokens, time) so a result can be
traced to exactly what produced it. No prompt text, no tools, no cluster steps. Standard library only (Python 3.12),
so it runs without the project environment.

Providers are in ``providers.toml`` (base URL and the variable that holds the key; the key never goes in the file).
The key comes from that environment variable, or else from ``keys.env`` next to this file (git-ignored; one
``NAME=value`` line per key, see ``keys.env.example``). An exported variable wins over the file.
The Swiss AI research platform is the default. From Python::

    import llm_api
    llm = llm_api.connect(model="CSCS-Inference/zai-org/GLM-5.3", log="runs/calls.jsonl")
    reply = llm.complete([{"role": "user", "content": prompt}], temperature=0.7, seed=1, max_tokens=32000)
    code = llm_api.last_code_block(reply.text)

``complete(..., stream=print_fn)`` streams the reply: ``print_fn`` gets each piece as it arrives (reasoning and
answer), and a connection silent for ``idle_s`` seconds fails instead of hanging for the whole ``timeout_s``.

From the shell::

  llm_api.py providers                          # the providers and whether their key is set
  llm_api.py models [--provider P]              # the models a provider's key can use
  llm_api.py check  [--provider P] --model M    # does the model answer with a usable Python block?

The provider defaults to ``PIPELINE_AGENT_PROVIDER``, then to the file's ``default``; the model to
``PIPELINE_AGENT_MODEL``. ``base_url`` with ``api_key_env`` names a provider that is not in the file.
"""

import argparse
import dataclasses
import datetime
import http.client
import json
import os
import pathlib
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
PROVIDERS_FILE = HERE / "providers.toml"
#: Optional, git-ignored: API keys as KEY=value lines, so they need not be exported in every shell.
KEYS_FILE = HERE / "keys.env"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


class LLMError(Exception):
    """The provider could not be reached or refused the request (after retries), or the setup is incomplete."""


@dataclasses.dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str

    def api_key(self, environ: Mapping[str, str]) -> str:
        key = environ.get(self.api_key_env, "")
        if not key:
            raise LLMError(
                f"no API key for provider {self.name!r}: export {self.api_key_env} or add "
                f"{self.api_key_env}=... to {KEYS_FILE}"
            )
        return key


def with_keys(environ: Mapping[str, str], path: pathlib.Path | None = KEYS_FILE) -> dict[str, str]:
    """``environ`` with the keys of ``keys.env`` added underneath: an exported variable wins over the file."""
    keys: dict[str, str] = {}
    if path is not None and path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.removeprefix("export ").split("=", 1)
            keys[name.strip()] = value.strip().strip("'\"")
    return {**keys, **environ}


def load_providers(path: pathlib.Path = PROVIDERS_FILE) -> tuple[str, dict[str, Provider]]:
    """The file's default provider name and every provider in it."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    providers = {
        name: Provider(name, str(entry["base_url"]).rstrip("/"), str(entry["api_key_env"]))
        for name, entry in data.get("providers", {}).items()
    }
    return str(data.get("default", "")), providers


def resolve_provider(
    provider: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    environ: Mapping[str, str] = os.environ,
    path: pathlib.Path = PROVIDERS_FILE,
) -> Provider:
    if base_url:
        if not api_key_env:
            raise LLMError("base_url needs api_key_env")
        return Provider("custom", base_url.rstrip("/"), api_key_env)
    default, providers = load_providers(path)
    name = provider or environ.get("PIPELINE_AGENT_PROVIDER") or default
    if name not in providers:
        raise LLMError(f"unknown provider {name!r}; known: {', '.join(sorted(providers))}")
    return providers[name]


@dataclasses.dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


@dataclasses.dataclass(frozen=True)
class Reply:
    text: str
    finish_reason: str  # "stop", or "length" when the reply hit max_tokens
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    reasoning: str = ""  # the model's separate reasoning text, when the server returns one (reasoning_content)
    reasoning_tokens: int = 0  # the part of completion_tokens spent thinking, when the server reports it
    cached_tokens: int = 0  # the part of prompt_tokens the server served from its prefix cache, when it reports it


class LLM:
    """One provider and one model. ``complete`` sends messages and returns the reply; every call is logged."""

    def __init__(
        self,
        provider: Provider,
        model: str,
        key: str,
        log: pathlib.Path | str | None = None,
        timeout_s: float = 900.0,
        retries: int = 4,
        idle_s: float = 120.0,
    ) -> None:
        self.provider = provider
        self.model = model
        self.key = key
        self.log = None if log is None else pathlib.Path(log)
        self.timeout_s = timeout_s
        self.retries = retries
        self.idle_s = idle_s
        self.usage = Usage()

    def _open(
        self, method: str, route: str, body: Mapping[str, Any] | None, timeout_s: float
    ) -> http.client.HTTPResponse:
        """Send a request and return the open response (headers received), retrying transient failures.

        ``timeout_s`` bounds every wait on the socket: the whole answer when it is not streamed, the silence between
        two pieces when it is."""
        url = f"{self.provider.base_url}/{route.lstrip('/')}"
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                response: http.client.HTTPResponse = urllib.request.urlopen(req, timeout=timeout_s)
                return response
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:2000]
                if exc.code in RETRY_STATUS and attempt < self.retries:
                    self._retry_note(attempt, f"{exc.code}")
                    continue
                raise LLMError(f"{method} {url} answered {exc.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.retries:
                    self._retry_note(attempt, str(exc))
                    continue
                raise LLMError(f"{method} {url} failed: {exc}") from None
        raise AssertionError("unreachable")

    def _retry_note(self, attempt: int, why: str) -> None:
        wait = 2**attempt * 5
        print(f"llm_api: {why}; retry {attempt + 1}/{self.retries} in {wait} s", file=sys.stderr, flush=True)
        time.sleep(wait)

    def request(self, method: str, route: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        with self._open(method, route, body, self.timeout_s) as response:
            answer: dict[str, Any] = json.loads(response.read().decode())
        return answer

    def _stream(self, body: Mapping[str, Any], on_text: Callable[[str], None]) -> dict[str, Any]:
        """POST a streamed completion and fold its server-sent events into one non-streamed-shaped answer."""
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        content: list[str] = []
        reasoning: list[str] = []
        answer: dict[str, Any] = {"model": None, "usage": None}
        finish = ""
        response = self._open("POST", "chat/completions", body, self.idle_s)
        try:
            with response:
                for event in _events(response):
                    answer["model"] = answer["model"] or event.get("model")
                    answer["usage"] = event.get("usage") or answer["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        # vLLM names the reasoning reasoning_content (older) or reasoning (newer), sometimes both.
                        for parts, piece in (
                            (reasoning, delta.get("reasoning_content") or delta.get("reasoning")),
                            (content, delta.get("content")),
                        ):
                            if piece:
                                parts.append(piece)
                                on_text(piece)
                        finish = choice.get("finish_reason") or finish
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"the stream broke after {len(content) + len(reasoning)} pieces: {exc}") from None
        if not finish:  # the server hung up mid-answer (seen with GLM after about 19 minutes)
            raise LLMError(f"the stream ended without a finish reason after {len(content) + len(reasoning)} pieces")
        message = {"content": "".join(content), "reasoning_content": "".join(reasoning)}
        answer["choices"] = [{"message": message, "finish_reason": finish}]
        return answer

    def models(self) -> list[str]:
        return sorted(str(entry["id"]) for entry in self.request("GET", "models").get("data", []))

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        seed: int | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        tag: str = "",
        stream: Callable[[str], None] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Reply:
        """One chat completion. Unset sampling values are left to the provider; ``tag`` is free text for the log.

        With ``stream``, the reply is streamed and each piece of text goes to ``stream`` as it arrives. ``extra`` is
        merged into the request body as is, for model-specific options such as
        ``{"chat_template_kwargs": {"enable_thinking": False}}``; it is logged with the sampling values."""
        sampling = {
            key: value
            for key, value in (
                ("temperature", temperature),
                ("seed", seed),
                ("max_tokens", max_tokens),
                # Reasoning models count their thinking in max_tokens; the Swiss AI platform honors this field.
                ("reasoning_effort", reasoning_effort),
            )
            if value is not None
        }
        sampling.update(extra or {})
        started = time.monotonic()
        body = {"model": self.model, "messages": list(messages), **sampling}
        answer = self.request("POST", "chat/completions", body) if stream is None else self._stream(body, stream)
        seconds = time.monotonic() - started
        usage = answer.get("usage") or {}
        choice = (answer.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        reply = Reply(
            text=str(message.get("content") or ""),
            finish_reason=str(choice.get("finish_reason") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            seconds=round(seconds, 3),
            reasoning=str(message.get("reasoning_content") or message.get("reasoning") or ""),
            reasoning_tokens=int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            cached_tokens=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        )
        self.usage.calls += 1
        self.usage.prompt_tokens += reply.prompt_tokens
        self.usage.completion_tokens += reply.completion_tokens
        self.usage.seconds += seconds
        if self.log is not None:
            record = {
                "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "tag": tag,
                "provider": self.provider.name,
                "base_url": self.provider.base_url,
                "model": self.model,
                "served_model": answer.get("model"),
                "sampling": sampling,
                "messages": list(messages),
                "usage": usage,
                **dataclasses.asdict(reply),
            }
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        return reply


def connect(
    model: str | None = None,
    provider: str | None = None,
    *,
    base_url: str | None = None,
    api_key_env: str | None = None,
    log: pathlib.Path | str | None = None,
    environ: Mapping[str, str] = os.environ,
    timeout_s: float = 900.0,
    idle_s: float = 120.0,
    keys_file: pathlib.Path | None = KEYS_FILE,
) -> LLM:
    """An ``LLM`` for a provider from providers.toml (or ``base_url`` + ``api_key_env``) and a model id."""
    environ = with_keys(environ, keys_file)
    chosen = resolve_provider(provider, base_url, api_key_env, environ)
    name = model or environ.get("PIPELINE_AGENT_MODEL", "")
    if not name:
        raise LLMError("name a model (model= or PIPELINE_AGENT_MODEL); `llm_api.py models` lists them")
    return LLM(chosen, name, chosen.api_key(environ), log=log, timeout_s=timeout_s, idle_s=idle_s)


def _events(response: http.client.HTTPResponse) -> Iterator[dict[str, Any]]:
    """The JSON payloads of a server-sent event stream, up to ``data: [DONE]``."""
    for raw in response:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        event: dict[str, Any] = json.loads(data)
        yield event


def last_code_block(text: str) -> str | None:
    """The last fenced Python block of a reply, or None."""
    blocks = CODE_BLOCK.findall(text)
    return blocks[-1] if blocks else None


# --- command line -------------------------------------------------------------------------------------------------


def cmd_providers(args: argparse.Namespace) -> int:
    default, providers = load_providers()
    for name, provider in sorted(providers.items()):
        mark = "*" if name == default else " "
        key = "key set" if with_keys(os.environ).get(provider.api_key_env) else f"{provider.api_key_env} not set"
        print(f"{mark} {name:10} {provider.base_url:40} {key}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    chosen = resolve_provider(args.provider, args.base_url, args.api_key_env)
    for model in LLM(chosen, "", chosen.api_key(with_keys(os.environ))).models():
        print(model)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """What a pipeline needs from a model: a reply with one complete, runnable Python block."""
    llm = connect(args.model, args.provider, base_url=args.base_url, api_key_env=args.api_key_env, log=args.log)
    task = (
        "Write a Python function `square(x)` that returns x * x. Answer with one line `Change: ...` and then the "
        "complete file in one ```python block, nothing after it."
    )
    reply = llm.complete([{"role": "user", "content": task}], tag="check")
    code = last_code_block(reply.text)
    namespace: dict[str, Any] = {}
    try:
        exec(code or "", namespace)
        works = namespace["square"](7) == 49
    except Exception:
        works = False
    print(
        f"provider {llm.provider.name}, model {llm.model}: {reply.prompt_tokens}+{reply.completion_tokens} tokens, "
        f"{reply.seconds:.1f} s"
    )
    print(f"code block: {'yes' if code else 'NO'}; it runs: {'yes' if works else 'NO'}; finish: {reply.finish_reason}")
    return 0 if works else 1


def main(argv: Sequence[str] | None = None) -> int:
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--provider", help="a provider from providers.toml")
    common.add_argument("--base-url", help="an OpenAI-compatible endpoint not in providers.toml")
    common.add_argument("--api-key-env", help="the variable holding that endpoint's key")
    sub.add_parser("providers", help="list the providers and whether their key is set")
    sub.add_parser("models", parents=[common], help="list the models a provider's key can use")
    check = sub.add_parser("check", parents=[common], help="test that a model answers with a usable code block")
    check.add_argument("--model")
    check.add_argument("--log", help="append the call to this JSONL file")
    args = top.parse_args(argv)
    commands = {"providers": cmd_providers, "models": cmd_models, "check": cmd_check}
    try:
        return commands[args.command](args)
    except LLMError as exc:
        print(f"llm_api: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
