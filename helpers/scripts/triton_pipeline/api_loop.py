# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Five iterations for one kernel through an LLM API: one cluster run each, every run's analysis in the next prompt.

The API campaign (``api_campaign.py``) calls ``run_kernel`` once per kernel, three kernels at a time. Each iteration
is one one-shot call and one cluster run:

1. The prompt is api_smoke's (rules, authoring guide, helpers, conventions example, manifest, initializer, NumPy
   reference) plus, from iteration 2 on, an analysis section built here: the best kernel so far with its medians,
   roofline row and ncu digest, the latest attempt if it was not the best (with its error log if it failed) and a
   history table. The reply is a ``## Hypothesis`` paragraph and one ```python block.
2. The module is saved as ``iter<i>/kernel.py`` and turned into a commit on top of the base without touching any
   checkout: git plumbing with a private index writes a commit whose only change is the kernel file, pinned by the ref
   ``refs/campaign/<campaign>/<kernel>/iter<i>`` (no branch, no worktree, never pushed). The cluster's revision check,
   the ledger rows and the ncu report names all key on that SHA. The commit is put into the worker's cluster checkout
   with ``sync.sh``, checked by the two static tests on the login node, and measured with ``gpu.sh -t 10 <slot> <sha> <kernel> S preset:L ncu:L ncu-full:L`` and ``PIPELINE_STOP_ON_FAIL=1``.
3. A reply with no code block, or a module the static tests refuse, gets one free retry call; if that fails too, the
   iteration counts with outcome ``no_code`` or ``static_failed``. Infrastructure failures (the API, ssh, sync, the
   submit limit) never count: the step is retried, and after ``infra_retries`` the kernel stops as ``infra_error``.

The prompt's files (guide, helpers, example, manifest, reference) come from ``Config.tree``, a plain export of the base
commit (``git archive``), never from the checkout the campaign was started in.

The campaign optimizes at ``Config.target`` (preset L, the size docs/sample_sc_triton.md reports at; S only checks
correctness). After the last iteration the best kernel (lowest L median among ``ok`` iterations) gets that protocol's
measurement in a fresh job, ``report:L:<run>``: run-framework at L with 1 warm-up and 20 timed calls, recorded in the
cluster's canon.db under canon run ``api-<campaign>``, where `hpcagent-bench plot kernel-speedups` and `compare` put it
beside the CPU baseline. A kernel that already has our hand-guided Triton file at the base commit gets the same
measurement of that file, under ``api-<campaign>-ours``.

Everything goes to ``<results>/<kernel>/``: ``iter<i>/`` (reply.md, kernel.py, gpu.out, roofline.txt, digest.txt,
result.json), ``calls.jsonl`` (llm_api's log), ``commands.log``, ``log.md`` and, at the end, ``summary.json``.
Nothing expensive is done twice after a disconnect or a kill: each reply is saved as ``iter<i>/call<k>.json`` the
moment it arrives, the GPU job as ``gpu.out`` and ``gpu.json`` the moment it ends, and the re-measurements as
``report.json`` and ``reference.json``; commits are dated like the base, so the same file gives the same SHA. An
iteration's result.json is written last; a resumed run redoes only the cheap steps of an unfinished iteration (the
commit, sync and static tests, the roofline) and reuses what was saved.
"""

import ast
import contextlib
import dataclasses
import datetime
import difflib
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, TypeVar

# Sibling tools: this folder is on sys.path when they run as scripts (tests load them into sys.modules).
import api_smoke
import llm_api

HERE = pathlib.Path(__file__).resolve().parent

T = TypeVar("T")
TARGET = "L"
STEPS = ("S", f"preset:{TARGET}", f"ncu:{TARGET}", f"ncu-full:{TARGET}")
REPORT = "L"
OUTCOMES = ("ok", "validation_failed", "error", "timeout", "module_state", "no_code", "static_failed")
DIGEST_CHARS = 8000
LOG_CHARS = 6000

FORMAT = """## Reply format

Reply with a line `## Hypothesis` followed by one paragraph, then the complete module in one ```python block. \
{what} The last ```python block in your reply is saved as `{module}_triton.py`, unchanged."""

#: Attempt 1, and every sample of the independent (parallel) arm: the full goal (correct and fast), nothing about
#: later attempts or feedback, so the first prompt is word for word the same in both arms. The GPU facts are in the
#: system message (kernel-implementer.md), which both arms see; no tips are added here, so the arms differ only in the
#: measurements the sequential arm gets back.
GOAL = (
    "Write a correct Triton implementation of this kernel that runs as fast as you can make it on the RTX 5060 Ti. "
    "Validation must pass at S and {target}; speed is the harness median at preset {target}."
)
FIRST = GOAL + " In the paragraph, say which design you chose and why."
#: Attempts 2 on (sequential arm only): the same goal, word for word, after ANALYSIS's measurements.
LATER = GOAL + " In the paragraph, say what the measurements above show and what you change."

#: Attempts 2 on (sequential arm only): the measurements of every earlier attempt, and no advice beyond them. It does
#: not say how many attempts are left, so a model cannot play safe or gamble near the end.
ANALYSIS = """## Your earlier attempts and what we measured

Below are the best kernel so far with everything we measured for it, your latest attempt if it was not the best, \
and the history of all attempts.

{best}
{latest}
### History

| attempt | outcome | S ms | {target} ms | {target} vs best | what failed | hypothesis |
|---|---|---|---|---|---|---|
{history}
"""

#: The latest attempt's code when a best exists, as a diff against the best (shown in full when the diff is longer).
LATEST_DIFF = "Its change against the best kernel (unified diff, best -> this attempt):\n\n```diff\n{diff}```\n\n"
LATEST_SAME = "Its code is identical to the best kernel's.\n\n"
#: Where the harness's worst offender lies, from the flat index and the output's shape in the manifest.
OFFENDER = "The worst offender, index {index} of `{name}` (shape {shape} at preset {preset}), is element {coords}.\n\n"
#: Campaign v4: the latest attempt failing exactly as an earlier one did, said outright. In ds-low-full and
#: ds-low-v3b the model repeated one failure for up to seven attempts without remarking on it. Facts only, like the
#: rest of the analysis: it names the repeat, not a remedy.
REPEATED = "It failed exactly as {attempts} did ({what}): the changes since then did not remove this failure.\n\n"
SAME_CODE = "Its code is identical to attempt {attempt}'s.\n\n"
#: Campaign v5: a latest attempt that validated but was slower, profiled beside the best (its full digest is shown
#: above), so the model sees what its change did to the hardware and not only that it was slower. A compact table of
#: the numbers every passing attempt records (roofline cells, the ncu summary, the digest's occupancy and stalls),
#: not a second full digest.
PROFILE_COMPARE = (
    "Its profile beside the best's, both at {target} (Nsight Compute; the heaviest kernel is the launch with the most "
    "GPU time):\n\n{table}\n\n"
)
PROFILE_ROWS = (
    "time at {target} (harness median)",
    "GPU time of all launches",
    "kernel launches",
    "bound, % of roof",
    "DRAM traffic",
    "L2 traffic",
    "compute / L2 / DRAM utilization",
    "heaviest kernel",
    "registers per thread",
    "achieved occupancy",
    "occupancy limited by",
    "top stall",
)

#: The knowledge base appended to the system message (generic Triton errors with fixes, reading a validation failure,
#: parallel granularity by dwarf). HTML comments hold its provenance and never reach the model.
KNOWLEDGE_FILE = HERE / "prompt" / "knowledge.md"


def knowledge(path: pathlib.Path = KNOWLEDGE_FILE) -> str:
    """The knowledge base without its HTML comments."""
    text = re.sub(r"<!--.*?-->\n?", "", path.read_text(), flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


KNOWLEDGE = knowledge()

RETRY_NO_CODE = "Your reply had no ```python block. Reply again in the format above, with the complete module."
RETRY_TRUNCATED = (
    "Your reply was cut off at the token limit before the module was complete. Reply again, shorter: the hypothesis "
    "paragraph and the complete module only."
)
RETRY_STATIC = """The repository's static tests refused this module (no state between calls, library rule):

```text
{output}
```

Fix it and reply again in the format above, with the complete module."""


class InfraError(Exception):
    """The API, ssh, sync or the cluster failed: not the kernel's fault, so it never counts as an iteration."""


@dataclasses.dataclass
class Config:
    """One campaign's settings; ``api_campaign.py`` fills it in and records it in campaign.json."""

    campaign: str
    repo: pathlib.Path
    base: str
    results: pathlib.Path
    tools: pathlib.Path = HERE
    model: str | None = None
    provider: str | None = None
    temperature: float | None = None
    max_tokens: int = 32000
    reasoning_effort: str | None = None
    iterations: int = 5
    minutes: int = 10
    steps: tuple[str, ...] = STEPS
    target: str = TARGET
    report: str = REPORT
    infra_retries: int = 3
    retry_wait_s: float = 60.0
    tree: pathlib.Path | None = None  # an export of ``base`` for the prompt's files; api_campaign.py makes it
    runner: str = ""  # who runs it and the tools' commit, recorded in every iteration (several people share a campaign)
    tools_sha: str = ""

    def base_tree(self) -> pathlib.Path:
        if self.tree is None:
            raise ValueError("Config.tree: export the base commit first (api_campaign.export_base)")
        return self.tree


@dataclasses.dataclass
class Shell:
    """Runs commands for one kernel, appending each command and its output to the kernel's commands.log."""

    log: pathlib.Path
    env: Mapping[str, str] | None = None

    def run(
        self, cmd: Sequence[str], *, cwd: pathlib.Path | None = None, env: Mapping[str, str] | None = None
    ) -> tuple[int, str]:
        started = time.monotonic()
        extra = {**(self.env or {}), **(env or {})}
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            env={**os.environ, **extra} if extra else None,
        )
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as f:
            f.write(f"\n$ {shlex.join(cmd)}  [exit {proc.returncode}, {time.monotonic() - started:.0f} s]\n")
            f.write(proc.stdout)
        return proc.returncode, proc.stdout

    def must(self, cmd: Sequence[str], *, cwd: pathlib.Path | None = None, env: Mapping[str, str] | None = None) -> str:
        code, out = self.run(cmd, cwd=cwd, env=env)
        if code != 0:
            raise InfraError(f"{shlex.join(cmd[:3])} ... exited {code}: {out.strip()[-300:]}")
        return out


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def write_json(path: pathlib.Path, data: object) -> None:
    """Write atomically, so a reader (or a resumed run) never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def site_env(tools: pathlib.Path) -> dict[str, str]:
    """PIPELINE_* from site.sh, the way every pipeline script reads them."""
    out = subprocess.run(
        ["bash", "-c", f"source {shlex.quote(str(tools / 'site.sh'))} && env"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if line.startswith("PIPELINE_") and "=" in line)


def seed_for(kernel: str, iteration: int, attempt: int) -> int:
    """A fixed seed per kernel, iteration and retry, so a rerun asks the same question."""
    return int(hashlib.sha256(f"{kernel}:{iteration}:{attempt}".encode()).hexdigest()[:8], 16) % 2**31


def hypothesis_of(text: str) -> str:
    """The paragraph after ``## Hypothesis``, else the text before the first code block."""
    hit = re.search(r"^#+\s*Hypothesis\s*$(.*?)(?=^```|^#+\s|\Z)", text, re.M | re.S | re.I)
    body = hit.group(1) if hit else text.split("```", 1)[0]
    return " ".join(body.split())[:1500]


def results_of(output: str) -> list[dict[str, Any]]:
    rows = []
    for line in output.splitlines():
        if line.startswith("RESULT {"):
            try:
                rows.append(json.loads(line.removeprefix("RESULT ")))
            except json.JSONDecodeError:
                continue
    return rows


def section(output: str, start: str, end: str) -> str:
    """The lines strictly between the first line starting with ``start`` and the next one starting with ``end``."""
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(start):
            body = []
            for rest in lines[i + 1 :]:
                if rest.startswith(end):
                    break
                body.append(rest)
            return "\n".join(body).strip()
    return ""


def digest_of(output: str) -> str:
    """The ncu-full digest that gpu_run.sh prints between ``== step ncu-full`` and the next RESULT or step line."""
    lines = output.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("== step ncu-full"):
            body = []
            for rest in lines[i + 1 :]:
                if rest.startswith(("RESULT ", "== step")):
                    break
                body.append(rest)
            return compact_digest("\n".join(body).strip())[:DIGEST_CHARS]
    return ""


SECTION_DURATION = re.compile(r"duration ([\d.]+) (ms|us|ns)")
TO_MS = {"ms": 1.0, "us": 1e-3, "ns": 1e-6}


def compact_digest(text: str) -> str:
    """Campaign v5: the digest without ncu's progress and warning lines, and its kernel sections ordered by GPU time,
    heaviest first, so the cut at DIGEST_CHARS drops the lightest kernels. Before v5 the cut fell in launch order and
    dropped the heaviest kernel's section for 19 of 164 passing attempts with a digest (ds-low-full, ds-low-v4)."""
    lines = [line for line in text.splitlines() if not line.startswith(("==PROF==", "==WARNING=="))]
    starts = [i for i, line in enumerate(lines) if line.startswith("== ")]
    if not starts:
        return "\n".join(lines)
    head, sections = lines[: starts[0]], []
    for n, i in enumerate(starts):
        body = lines[i : starts[n + 1] if n + 1 < len(starts) else len(lines)]
        m = SECTION_DURATION.search("\n".join(body))
        sections.append((float(m[1]) * TO_MS[m[2]] if m else 0.0, n, body))
    sections.sort(key=lambda t: (-t[0], t[1]))
    return "\n".join(head + [line for _, _, body in sections for line in body])


#: The harness's words when no compiled reference answered, so nothing judged the kernel.
REFERENCE_CRASHED = "no compiled reference answered"


def classify(output: str, rows: list[dict[str, Any]], target: str = TARGET) -> tuple[str, dict[str, float | None], str]:
    """(outcome, {preset: median}, error text) of one gpu.sh run. Raises InfraError when the cluster, not the kernel,
    failed (revision check, submit limit)."""
    if "REVISION CHECK FAILED" in output or "gpu.sh: gave up" in output:
        raise InfraError(section(output, "== revision check", "REVISION CHECK") or output.strip()[-300:])
    harness = [r for r in rows if r.get("kind") == "harness"]
    medians: dict[str, float | None] = {str(r.get("preset")): r.get("median_ms") for r in harness}
    log = section(output, "== harness log", "== end harness log")[-LOG_CHARS:]
    if "MODULE STATE ERROR" in output:
        return "module_state", medians, "probe.py found module-level state that changed between calls (forbidden)."
    if not harness:
        if "REVISION CHECK OK" not in output:
            raise InfraError("gpu.sh printed neither a revision check nor a result: " + output.strip()[-300:])
        return "timeout", medians, log or "The job ended before any harness step finished (time limit or a hang)."
    failed = [r for r in harness if r.get("status") != "SUCCESS"]
    if failed:
        first = failed[0]
        text = log or str(first.get("reason") or "")
        if REFERENCE_CRASHED in text and not re.search(r"(numeric|integer) mismatch|non-finite|NaN position", text):
            # No CPU reference produced an answer to compare with (a setup failure such as the NUMA refusal): the
            # kernel was never judged, so this is never its outcome.
            raise InfraError("no reference answer to validate against: " + text.strip()[-300:])
        if "TIMEOUT" in text or "TIMEOUT" in str(first.get("reason")):
            return "timeout", medians, text
        # A comparison line also marks a row parse_harness.py called UNVALIDATED before it knew 1.0.5's wording.
        invalid = first.get("status") == "FAILED" or re.search(r": vs \w+: |did not validate", text)
        return ("validation_failed" if invalid else "error"), medians, text
    if medians.get(target) is None:
        return "timeout", medians, log or f"The job ended before preset {target} finished (time limit or a hang)."
    return "ok", medians, ""


def roofline_cells(table: str) -> dict[str, str]:
    """The data row of a one-SHA ``roofline.py report`` table, by column name."""
    rows = [line for line in table.splitlines() if line.startswith("|")]
    if len(rows) < 3:
        return {}
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    cells = [c.strip() for c in rows[-1].strip("|").split("|")]
    return dict(zip(head, cells, strict=False))


STEP_DONE = re.compile(r"^== step done (\S+) (\d+)s$", re.M)
STEP_WALL = re.compile(r"^== step (\S+)\nstep wall time: (\d+)s$", re.M)
JOB_START = re.compile(r"^job start: (\d+)$", re.M)


def step_seconds(output: str) -> dict[str, int]:
    """Each GPU step's wall time from gpu_run.sh's output: ``== step done`` lines, and for a harness step that failed
    (and so printed no ``step done``) its ``step wall time``."""
    seconds = {step: int(n) for step, n in STEP_WALL.findall(output)}
    seconds.update({step: int(n) for step, n in STEP_DONE.findall(output)})
    return seconds


# -- the report measurement's statistics (Hoefler & Belli, SC15: medians with nonparametric intervals) -------------

CANON_LINE = re.compile(r"^CANON (\{.*\})$", re.M)
GPU_LINE = re.compile(r"^host: (\S+)\s+gpu: ([^,]+), ([^,]+), (\S+)", re.M)
GPU_STATE_LINE = re.compile(r"^gpu state: ([^:]+): (.*)$", re.M)
#: gpu_run.sh's GPU_STATE query, in order.
GPU_STATE_FIELDS = (
    "sm_mhz",
    "max_sm_mhz",
    "mem_mhz",
    "max_mem_mhz",
    "power_w",
    "power_limit_w",
    "temperature_c",
    "persistence_mode",
    "compute_mode",
    "throttle_reasons",
)
#: The report's confidence intervals cover the median with at least this probability.
CI_LEVEL = 0.95
#: No interval from fewer samples (with 5 or fewer, no pair of order statistics reaches 95 %).
MIN_REPS = 6


def median_ci(reps: Sequence[float], level: float = CI_LEVEL) -> dict[str, Any] | None:
    """The median of ``reps`` and a distribution-free confidence interval for it (no normality assumed): the order
    statistics x(k) and x(n+1-k), with k the largest rank whose binomial(n, 1/2) tail P(X <= k-1) is at most
    (1 - level) / 2. ``ci_level`` is the interval's exact coverage, at least ``level``: ranks 6 and 15 of 20 cover
    the median with probability 0.959. None with fewer than :data:`MIN_REPS` samples."""
    xs = sorted(float(x) for x in reps)
    n = len(xs)
    if n < MIN_REPS:
        return None

    def tail(k: int) -> float:  # P(X <= k - 1) for X ~ binomial(n, 1/2)
        return sum(math.comb(n, i) for i in range(k)) / 2**n

    k = max((k for k in range(1, n // 2 + 1) if tail(k) <= (1 - level) / 2), default=0)
    if not k:
        return None
    return {
        "n": n,
        "median_ms": statistics.median(xs),
        "ci_low_ms": xs[k - 1],
        "ci_high_ms": xs[n - k],
        "ci_level": round(1 - 2 * tail(k), 4),
    }


def mann_whitney_p(a: Sequence[float], b: Sequence[float]) -> float | None:
    """The two-sided p-value of the Mann-Whitney U test that ``a`` and ``b`` come from one distribution: the normal
    approximation with tie and continuity corrections (good from about 10 samples a side). None if a side is
    empty."""
    n1, n2 = len(a), len(b)
    if not n1 or not n2:
        return None
    pooled = sorted([(float(x), 0) for x in a] + [(float(x), 1) for x in b])
    rank_sum, ties, i = 0.0, 0.0, 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        rank_sum += (i + j + 2) / 2 * sum(1 for _, g in pooled[i : j + 1] if g == 0)
        ties += (j - i + 1) ** 3 - (j - i + 1)
        i = j + 1
    u = rank_sum - n1 * (n1 + 1) / 2
    n = n1 + n2
    variance = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if variance <= 0:
        return 1.0
    z = max(0.0, abs(u - n1 * n2 / 2) - 0.5) / math.sqrt(variance)
    return min(1.0, math.erfc(z / math.sqrt(2)))


def gpu_states(output: str) -> dict[str, dict[str, Any]]:
    """gpu_run.sh's ``gpu state: <step>: ...`` lines by step (``idle`` before the first one): clocks, power,
    temperature, persistence and compute mode, throttle reasons. A line nvidia-smi refused keeps its text."""
    states: dict[str, dict[str, Any]] = {}
    for label, line in GPU_STATE_LINE.findall(output):
        values = [v.strip() for v in line.split(",")]
        if len(values) != len(GPU_STATE_FIELDS):
            states[label] = {"raw": line.strip()[:200]}
            continue
        parsed: dict[str, Any] = {}
        for name, value in zip(GPU_STATE_FIELDS, values, strict=True):
            hit = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?: (?:MHz|W))?", value)
            parsed[name] = float(hit.group(1)) if hit else value
        states[label] = parsed
    return states


def job_facts(output: str) -> dict[str, Any]:
    """The node, GPU, driver and GPU states a GPU job's output names (empty where it names none)."""
    facts: dict[str, Any] = {}
    if hit := GPU_LINE.search(output):
        facts.update(host=hit.group(1), gpu=hit.group(2).strip(), driver=hit.group(3).strip())
    if states := gpu_states(output):
        facts["gpu_state"] = states
    return facts


def report_samples(output: str) -> dict[str, Any]:
    """What a report job's output holds beyond its printed median: the job's facts (:func:`job_facts`) and, from the
    canon row it wrote (gpu_run.sh's ``CANON`` line), the timed runs (CUDA events) with their median and confidence
    interval (:func:`median_ci`)."""
    found = job_facts(output)
    rows = [json.loads(line) for line in CANON_LINE.findall(output)]
    reps = [float(x) for x in (rows[-1].get("reps_ms") or [])] if rows else []
    if reps:
        found.update(timer=rows[-1].get("timer", "cuda_events"), reps_ms=reps, **(median_ci(reps) or {}))
    return found


def compare(report: Mapping[str, Any] | None, reference: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The LLM's best kernel (``report``) against our hand-guided file (``reference``), each measured in its own
    fresh job at the report size. The verdict is ``llm_faster`` or ``ours_faster`` when the two medians' confidence
    intervals do not overlap, else ``overlap``; beside it the Mann-Whitney p-value and the speedup of the LLM's kernel
    (reference median / report median) with the bounds the intervals' ends give. Both rest on the timed runs inside
    one job each: they say how sure the ranking is against run-to-run noise, not against another job, node or LLM
    sample. None unless both have timed runs at the same size."""
    if not report or not reference or report.get("size") != reference.get("size"):
        return None
    a, b = report.get("reps_ms") or [], reference.get("reps_ms") or []
    ra, rb = median_ci(a), median_ci(b)
    if not ra or not rb:
        return None
    if ra["ci_high_ms"] < rb["ci_low_ms"]:
        verdict = "llm_faster"
    elif ra["ci_low_ms"] > rb["ci_high_ms"]:
        verdict = "ours_faster"
    else:
        verdict = "overlap"
    return {
        "verdict": verdict,
        "speedup": rb["median_ms"] / ra["median_ms"],
        "speedup_low": rb["ci_low_ms"] / ra["ci_high_ms"],
        "speedup_high": rb["ci_high_ms"] / ra["ci_low_ms"],
        "mann_whitney_p": mann_whitney_p(a, b),
        "ci_level": min(ra["ci_level"], rb["ci_level"]),
        "same_node": bool(report.get("host")) and report.get("host") == reference.get("host"),
        "same_driver": bool(report.get("driver")) and report.get("driver") == reference.get("driver"),
    }


def ncu_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The ``ncu:`` row's roofline inputs in short: kernel time, DRAM and L2 traffic, FLOPs, and each launch."""
    row = next((r for r in rows if r.get("kind") == "ncu"), None)
    if row is None:
        return None
    launches = row.get("launches") or []
    digits = {"time_ms": 4, "dram_pct": 1, "sm_pct": 1, "regs": 0, "warps_active_pct": 1}

    def short(value: object, n: int) -> object:
        return round(value, n) if isinstance(value, float) else value

    return {
        "params": row.get("params"),
        "kernel_time_ms": short(row.get("kernel_time_ms"), 4),
        "dram_read_MB": short(row.get("dram_read_MB"), 1),
        "dram_write_MB": short(row.get("dram_write_MB"), 1),
        "l2_MB": short(row.get("l2_MB"), 1),
        "flops": row.get("flops"),
        "launch_count": len(launches),
        "launches": [
            {"name": launch.get("name"), **{k: short(launch.get(k), n) for k, n in digits.items()}}
            for launch in launches[:8]
        ],
    }


@dataclasses.dataclass
class Kernel:
    """Where one kernel's files are and what it already holds."""

    name: str
    dwarf: str
    module: str
    rel_file: str
    has_ours: bool


def describe(tree: pathlib.Path, kernel: str) -> Kernel:
    """The kernel's files in an export of the base; ``has_ours`` says whether the base holds our Triton file."""
    kdir = api_smoke.kernel_dir(tree, kernel)
    module = api_smoke.module_name(kdir)
    file = kdir / f"{module}_triton.py"
    return Kernel(kernel, kdir.parent.name, module, file.relative_to(tree).as_posix(), file.is_file())


def _block(text: str, key: str) -> list[str]:
    """The indented lines under a top-level ``key:`` of a manifest (no YAML library in the tools' environment)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.rstrip() == f"{key}:":
            body = []
            for rest in lines[i + 1 :]:
                if rest.strip() and not rest.startswith((" ", "#")):
                    break
                body.append(rest)
            return body
    return []


def _shape_value(node: ast.AST, names: Mapping[str, int]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return names[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_shape_value(node.operand, names)
    if isinstance(node, ast.BinOp):
        ops = {ast.Add: int.__add__, ast.Sub: int.__sub__, ast.Mult: int.__mul__, ast.FloorDiv: int.__floordiv__}
        op = ops.get(type(node.op))
        if op is not None:
            return op(_shape_value(node.left, names), _shape_value(node.right, names))
    raise ValueError(ast.dump(node))


def output_shape(manifest: str, name: str, preset: str) -> tuple[int, ...] | None:
    """The shape of manifest argument ``name`` at ``preset``, or None when the manifest does not say it simply."""
    params: dict[str, int] = {}
    inside = False
    for line in _block(manifest, "parameters"):
        if hit := re.match(r"^  (\w+):\s*(\{.*\})?\s*$", line):
            inside = hit.group(1) == preset
            if inside and hit.group(2):
                params.update({k: int(v) for k, v in re.findall(r"(\w+):\s*(-?\d+)\b", hit.group(2))})
        elif inside and (hit := re.match(r"^    (\w+):\s*(-?\d+)\s*(#.*)?$", line)):
            params[hit.group(1)] = int(hit.group(2))
    for line in _block(manifest, "args"):
        hit = re.match(rf"^  {re.escape(name)}:\s*\{{.*?shape:\s*\"([^\"]+)\"", line)
        if hit:
            try:
                tree = ast.parse(hit.group(1), mode="eval").body
                dims = tree.elts if isinstance(tree, ast.Tuple) else [tree]
                shape = tuple(_shape_value(d, params) for d in dims)
            except (SyntaxError, ValueError, KeyError):
                return None
            return shape if shape and all(d > 0 for d in shape) else None
    return None


def offender_note(error: str, manifest: str) -> str:
    """The worst offender's coordinates (C order) for the first numeric mismatch in ``error``, or ''."""
    hit = re.search(r"(\w+): (?:numeric|integer) mismatch: .*?worst offender index (\d+)", error)
    preset = re.search(r" on the (\w+) dataset", error)
    if not hit or not preset:
        return ""
    name, index = hit.group(1), int(hit.group(2))
    shape = output_shape(manifest, name, preset.group(1))
    if shape is None or len(shape) < 2 or index >= math.prod(shape):
        return ""  # a 1-D output's index is already its coordinate
    coords, rest = [], index
    for dim in reversed(shape):
        coords.append(rest % dim)
        rest //= dim
    return OFFENDER.format(
        index=index,
        name=name,
        shape=tuple(shape),
        preset=preset.group(1),
        coords=tuple(reversed(coords)),
    )


def code_diff(best: str, latest: str) -> str:
    """LATEST_DIFF for ``latest`` against ``best`` (or LATEST_SAME); '' when the diff is longer than the code."""
    lines = list(difflib.unified_diff(best.splitlines(True), latest.splitlines(True), "best", "this attempt", n=3))
    if not lines:
        return LATEST_SAME
    diff = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    return LATEST_DIFF.format(diff=diff) if len(diff) < len(latest) else ""


MISMATCH = re.compile(r"(\w+): (?:numeric|integer) mismatch: (\d+) of (\d+) elements, max rel error ([\d.e+-]+)")
NAN_PLACES = re.compile(r"(\w+): NaN position mismatch: expected (\d+) NaN, got (\d+)")
DATASET = re.compile(r"on the (\w+) dataset")
EXCEPTION = re.compile(r"\b(\w*(?:Error|Exception)|OutOfResources)(?::[ \t]*|\(['\"]?)([^\n]*)")
#: A failure_of line this vague names no cause, so two of them are never called the same failure.
VAGUE = ("error", "wrong values")
LINE_COL = re.compile(r"\bat \d+:\d+:?")


def failure_of(record: Mapping[str, Any]) -> str | None:
    """What failed, in one short line that two attempts share only when they failed the same way: the preset and
    the mismatch (output, count, max error), or the final exception without its source position. None for a pass.
    A Triton CompilationError wraps the real exception, so the innermost other one names the failure."""
    outcome = record.get("outcome")
    if outcome == "ok":
        return None
    error = str(record.get("error") or "")
    presets = DATASET.findall(error)
    at = f"{presets[-1]}: " if presets else ""
    if outcome == "validation_failed":
        m = MISMATCH.search(error)
        if m:
            return f"{at}`{m[1]}` {m[2]} of {m[3]} elements wrong, max rel error {m[4]}"
        m = NAN_PLACES.search(error)
        return f"{at}`{m[1]}` NaN in the wrong places (expected {m[2]}, got {m[3]})" if m else f"{at}wrong values"
    if outcome == "timeout":
        return f"{at}timeout"
    if outcome == "error":
        hits = [(kind, msg) for kind, msg in EXCEPTION.findall(error) if kind != "CompilationError"]
        if hits:
            kind, msg = hits[-1]
            msg = LINE_COL.sub("", msg).strip()
            msg = (msg[:-2] if msg.endswith(("')", '")')) else msg).strip()[:120]
            return f"{at}{kind}: {msg}" if msg else f"{at}{kind}"
        return f"{at}error"
    return str(outcome)


def attempts_text(numbers: Sequence[int]) -> str:
    """'attempt 4', 'attempts 4 and 6', 'attempts 4, 5 and 6'."""
    if len(numbers) == 1:
        return f"attempt {numbers[0]}"
    return "attempts " + ", ".join(str(n) for n in numbers[:-1]) + f" and {numbers[-1]}"


def repeat_note(done: Sequence[Mapping[str, Any]], best: Mapping[str, Any] | None) -> str:
    """For the latest attempt: the earlier attempts it failed exactly like, and the earlier attempt (other than the
    best, which the diff covers) whose code it repeats. Empty when it repeats nothing."""
    latest, earlier = done[-1], done[:-1]
    note = ""
    what = failure_of(latest)
    if what is not None and what.rpartition(": ")[2] not in VAGUE:
        same = [int(r["iteration"]) for r in earlier if failure_of(r) == what]
        if same:
            note += REPEATED.format(attempts=attempts_text(same), what=what)
    code = latest.get("code")
    twins = [
        int(r["iteration"])
        for r in earlier
        if code and r.get("code") == code and (best is None or r["iteration"] != best["iteration"])
    ]
    if twins:
        note += SAME_CODE.format(attempt=twins[-1])
    return note


DIGEST_KERNEL = re.compile(r"^== (\S+)", re.M)
OCCUPANCY = re.compile(r"achieved ([\d.]+) %(?:; limited by ([^(;\n]+))?")
STALL = re.compile(r"Stalls[^:]*: (\w+) ([\d.]+) \((\d+)%\)")


def digest_kernel(digest: str, name: str) -> dict[str, str]:
    """The digest section of the kernel ``name`` (ncu's launch name; the digest heads each section with a short one):
    its achieved occupancy, what limits it, and its top stall. Empty when the digest has no such section."""
    heads = list(DIGEST_KERNEL.finditer(digest))
    for i, head in enumerate(heads):
        short = head[1]
        if short == name or short in name:
            end = heads[i + 1].start() if i + 1 < len(heads) else len(digest)
            text = digest[head.start() : end]
            facts: dict[str, str] = {}
            if m := OCCUPANCY.search(text):
                facts["occupancy"] = f"{float(m[1]):.0f} %"
                if m[2]:
                    facts["limit"] = m[2].strip()
            if m := STALL.search(text):
                facts["stall"] = f"{m[1]} ({m[3]} % of stall cycles)"
            return facts
    return {}


def profile_facts(record: Mapping[str, Any], target: str) -> list[str] | None:
    """One value per PROFILE_ROWS for a passing attempt; None without a roofline or ncu summary."""
    cells, ncu = record.get("roofline_cells") or {}, record.get("ncu") or {}
    if not cells or not ncu:
        return None
    launches = [launch for launch in ncu.get("launches") or [] if launch.get("time_ms") is not None]
    top = max(launches, key=lambda launch: float(launch["time_ms"])) if launches else {}
    name = str(top.get("name") or "")
    extra = digest_kernel(str(record.get("digest") or ""), name) if name else {}
    regs = top.get("regs")
    return [
        f"{fmt_ms(record['medians'].get(target))} ms",
        f"{fmt_ms(ncu.get('kernel_time_ms'))} ms",
        str(ncu.get("launch_count") or len(launches) or "-"),
        f"{cells.get('bound', '-')}, {cells.get('% of roof', '-')}",
        f"{cells.get('DRAM MB', '-')} MB",
        f"{cells.get('L2 MB', '-')} MB",
        f"{cells.get('compute', '-')} / {cells.get('L2', '-')} / {cells.get('DRAM', '-')}",
        f"`{name[:48]}` ({fmt_ms(top.get('time_ms'))} ms)" if name else "-",
        f"{float(regs):.0f}" if regs is not None else "-",
        extra.get("occupancy", "-"),
        extra.get("limit", "-"),
        extra.get("stall", "-"),
    ]


def profile_compare(best: Mapping[str, Any], latest: Mapping[str, Any], target: str) -> str:
    """The latest (validated, slower) attempt's profile beside the best's, as a table; empty without both."""
    a, b = profile_facts(best, target), profile_facts(latest, target)
    if a is None or b is None:
        return ""
    lines = [
        f"| | best (attempt {best['iteration']}) | latest (attempt {latest['iteration']}) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {label.format(target=target)} | {x.replace('|', '/')} | {y.replace('|', '/')} |"
        for label, x, y in zip(PROFILE_ROWS, a, b, strict=True)
    ]
    return PROFILE_COMPARE.format(target=target, table="\n".join(lines))


def fmt_ms(value: object) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "-"


#: Edits to the rules (kernel-implementer.md, written for a Claude Code agent with tools and a report) for one-shot API
#: calls; each pattern must match once, or the campaign refuses to start. The batch workflow measures S and M only and
#: the campaign other sizes, so the size sentences are replaced; the rest drop what the model cannot do (run the
#: tests, write a report) and internal jargon, and say how the library rule's docstring line is checked.
RULE_EDITS = (
    (r"\(run it on your\s+files\)", "(checked before every GPU run)"),
    (r"\(static, run it on your\s+files\)", "(static, checked before every GPU run)"),
    (
        r"line in the module docstring\.",
        "line in the module docstring. A module without CuPy library calls has no `Library:` line at all (a "
        "`Library: none` line is refused).",
    ),
    (r"Measure only there;\s+never tune against.*?smoke test only\)\.", "Every measurement is made there."),
    (
        r", as in the supervisor's protocol\.\s+The\s+pipeline defaults to it and the ledger records the resolved "
        r"dtype\.",
        "; the harness measures your module that way.",
    ),
    (
        r"For now\s+the graded sizes are presets S and M.*?not run in batches\.",
        "In this run each attempt is validated at preset S and timed and profiled at preset {target}; the reported "
        "number is a fresh measurement at {report} (1 warm-up and 20 timed calls).",
    ),
    (
        r"For now only\s+S and M are measured.*?say so in the report\.",
        "At {sizes} most working sets are far larger than L2, so design for DRAM traffic.",
    ),
)


def campaign_system(system: str, target: str, report: str) -> str:
    """The system message with RULE_EDITS applied for this campaign's sizes."""
    sizes = target if target == report else f"{target} and {report}"
    for pattern, text in RULE_EDITS:
        new, hits = re.subn(pattern, text.format(target=target, report=report, sizes=sizes), system, flags=re.S)
        if hits != 1:
            raise ValueError(f"the rules no longer contain /{pattern}/: update api_loop.RULE_EDITS")
        system = new
    return system + "\n\n" + KNOWLEDGE


#: The user message's order (part of the prompt hash): see campaign_prompt.
PROMPT_ORDER = "harness, helpers, example, task, manifest, initializer, reference, analysis, format"


#: docs/triton_authoring.md's sections that contradict the campaign (from v3b on): its "Precision" section tells a
#: scientific baseline to validate at float64, and "Check and time it" shows `-d float64` commands, while the campaign
#: runs `fp32-if-allowed`. In ds-low-full, kernels whose manifest has no `allowed_precisions` ran at float32 while the
#: model often designed for float64. Each section is replaced, from its heading to the next one.
AUTHORING_EDITS = (
    (
        "## Precision",
        "## Precision\n\nThis campaign validates and times every kernel at `fp32-if-allowed`: float32 where the "
        "kernel's manifest lists `fp32` under `allowed_precisions` (a manifest without that line allows fp64 and fp32, "
        "so it runs at float32), else float64. The task names the precision this kernel runs at: design and optimize "
        "for that one. The module must still work at both float32 and float64 (no float32-only calls such as "
        "`tl.div_rn` or `tl.sqrt_rn`; the helpers' `div_rn` and `sqrt_rn` round correctly in both): accumulate in the "
        "element type of the tensors (`x.dtype.element_ty`), and do not rely on `tl.dot` for fp64: the shared "
        "`matmul` helper reduces fp64 products without it.",
    ),
    (
        "## Check and time it",
        "## Check and time it\n\nThe campaign runs every check for you: the static tests, then validation at preset S, "
        "timing and Nsight Compute at L, all at the precision the task names.",
    ),
)
#: The task's line on this kernel's precision.
TASK_PRECISION = "Precision: this run validates and times this kernel at **{dtype}** ({why})."


def allowed_precisions(manifest: str) -> tuple[str, ...] | None:
    """The manifest's ``allowed_precisions`` (flow ``[a, b]`` or block ``- a`` lines), or None without that key."""
    lines = manifest.splitlines()
    for i, line in enumerate(lines):
        if hit := re.match(r"^allowed_precisions:\s*(.*?)\s*(#.*)?$", line):
            if hit.group(1):
                return tuple(re.findall(r"[\w]+", hit.group(1)))
            items = []
            for rest in lines[i + 1 :]:
                if item := re.match(r"^\s*-\s*(\w+)", rest):
                    items.append(item.group(1))
                elif rest.strip() and not rest.lstrip().startswith("#"):
                    break
            return tuple(items)
    return None


def run_dtype(manifest: str) -> tuple[str, str]:
    """(dtype, why) under `fp32-if-allowed`, as ``hpcagent_bench.spec.kernel_datatype`` resolves it: float32 when
    ``fp32`` is allowed, and a manifest without ``allowed_precisions`` allows fp64 and fp32."""
    allowed = allowed_precisions(manifest)
    if allowed is None:
        return "float32", "its manifest has no `allowed_precisions`, so fp64 and fp32 are allowed"
    if "fp32" in allowed:
        return "float32", f"its manifest's `allowed_precisions` are {', '.join(allowed)}"
    return "float64", f"its manifest's `allowed_precisions` are {', '.join(allowed)}, without fp32"


def campaign_authoring(text: str) -> str:
    """docs/triton_authoring.md with AUTHORING_EDITS applied; raises when a section went missing."""
    for heading, replacement in AUTHORING_EDITS:
        pattern = rf"^{re.escape(heading)}\n.*?(?=^## |\Z)"
        text, hits = re.subn(pattern, replacement + "\n\n", text, flags=re.S | re.M)
        if hits != 1:
            raise ValueError(
                f"triton_authoring.md no longer has one {heading!r} section: update api_loop.AUTHORING_EDITS"
            )
    return text.strip()


def campaign_prompt(tree: pathlib.Path, kernel: str) -> list[dict[str, str]]:
    """api_smoke's prompt with the material every kernel shares first (how the harness calls a module, the helpers,
    the example kernel) and the task and the kernel's own files after it, so a server that caches prompt prefixes can
    reuse the system message and the shared block across kernels and iterations. The authoring guide's precision
    sections are the campaign's (AUTHORING_EDITS), and the task names the precision this kernel runs at."""
    sections = api_smoke.USER.split("\n\n## ")
    if len(sections) != 7 or not sections[1].startswith("How the harness calls"):
        raise ValueError("api_smoke.USER changed its sections: update api_loop.campaign_prompt")
    task, shared, own = sections[0], sections[1:4], sections[4:]
    user = "\n\n## ".join(["## " + shared[0], *shared[1:], "Your task\n\n" + task + "\n\n{precision}", *own])
    fields = api_smoke.prompt_fields(tree, kernel)
    dtype, why = run_dtype((api_smoke.kernel_dir(tree, kernel) / f"{kernel}.yaml").read_text())
    fields.update(
        authoring=campaign_authoring(fields["authoring"]), precision=TASK_PRECISION.format(dtype=dtype, why=why)
    )
    return [
        {"role": "system", "content": api_smoke.system_message(tree)},
        {"role": "user", "content": user.format(**fields)},
    ]


def build_messages(
    base: list[dict[str, str]],
    kernel: Kernel,
    done: list[dict[str, Any]],
    total: int,
    target: str = TARGET,
    report: str = REPORT,
) -> list[dict[str, str]]:
    """api_smoke's prompt, plus the analysis of every earlier iteration and the reply format."""
    attempt = len(done) + 1
    user = base[1]["content"]
    if done:
        ok = [r for r in done if r["outcome"] == "ok"]
        best = min(ok, key=lambda r: r["medians"][target]) if ok else None
        latest = done[-1]
        best_text = "### Best so far\n\nNo attempt has validated yet.\n"
        if best is not None:
            best_text = (
                f"### Best so far: attempt {best['iteration']}\n\n"
                f"Harness medians: S {fmt_ms(best['medians'].get('S'))} ms (S is mostly launch overhead and noisy), "
                f"{target} {fmt_ms(best['medians'].get(target))} ms.\n\n"
                f"Hardware roofline at {target} (measured for this version; % of roof = the highest utilization):\n\n"
                f"{best.get('roofline') or '(not available)'}\n\n"
                f"Nsight Compute digest at {target} (occupancy limiter, stall reasons, ncu rules with estimated speedups, hot "
                f"source lines):\n\n```text\n{best.get('digest') or '(not available)'}\n```\n\n"
                f"Its code:\n\n```python\n{best['code']}```\n"
            )
        latest_text = ""
        if best is None or latest["iteration"] != best["iteration"]:
            latest_text = (
                f"### Latest attempt: {latest['iteration']}, outcome {latest['outcome']}\n\n"
                f"Its hypothesis: {latest.get('hypothesis') or '(none)'}\n\n"
            )
            if latest["outcome"] == "ok":
                latest_text += f"It validated but was slower: {target} {fmt_ms(latest['medians'].get(target))} ms.\n\n"
                if best is not None:
                    latest_text += profile_compare(best, latest, target)
            if latest.get("error"):
                latest_text += f"What went wrong:\n\n```text\n{latest['error']}\n```\n\n"
                latest_text += latest.get("offender") or ""
            latest_text += repeat_note(done, best)
            if latest.get("code"):
                diff = code_diff(best["code"], latest["code"]) if best is not None else ""
                latest_text += diff or f"Its code:\n\n```python\n{latest['code']}```\n\n"
        best_m = best["medians"][target] if best is not None else None
        history = []
        for r in done:
            m = r["medians"].get(target) if r["outcome"] == "ok" else None
            ratio = f"{m / best_m:.2f}x" if m and best_m else "-"
            hyp = (r.get("hypothesis") or "").replace("|", "/")[:200]
            failed = (failure_of(r) or "").replace("|", "/")
            history.append(
                f"| {r['iteration']} | {r['outcome']} | {fmt_ms(r['medians'].get('S'))} | {fmt_ms(m)} | {ratio} | "
                f"{failed} | {hyp} |"
            )
        user += "\n\n" + ANALYSIS.format(
            attempt=attempt,
            total=total,
            target=target,
            best=best_text,
            latest=latest_text,
            history="\n".join(history),
        )
    what = (LATER if done else FIRST).format(target=target)
    user += "\n\n" + FORMAT.format(what=what, module=kernel.module)
    system = campaign_system(base[0]["content"], target, report)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class Runner:
    """One kernel's iterations in one worker's cluster slot."""

    def __init__(
        self,
        cfg: Config,
        kernel: str,
        slot: str,
        *,
        stop: Callable[[], bool] = lambda: False,
        note: Callable[[str], None] = lambda _: None,
        saved: Callable[[], None] = lambda: None,
    ) -> None:
        self.cfg = cfg
        self.saved = saved  # called after each iteration or measurement is written (the database upload)
        self.slot = slot
        self.stop = stop
        self.note = note
        self.dir = cfg.results / kernel
        self.shell = Shell(self.dir / "commands.log", env={"PIPELINE_STOP_ON_FAIL": "1"})
        self.env = site_env(cfg.tools)
        self.name = kernel
        self.kernel = Kernel(kernel, "", "", "", has_ours=False)  # filled in by run()
        self.refs = f"refs/campaign/{cfg.campaign}/{kernel}"
        self.llm: llm_api.LLM | None = None
        self.timings: dict[str, float] = {}  # seconds per phase of the current iteration or measurement

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Adds the block's wall time to ``self.timings[name]`` (retries and waits included)."""
        started = time.monotonic()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + time.monotonic() - started

    def take_timings(self) -> dict[str, float]:
        taken, self.timings = {k: round(v, 1) for k, v in self.timings.items()}, {}
        return taken

    # -- retries -------------------------------------------------------------------------------------------------

    def retried(self, what: str, fn: Callable[[], T]) -> T:
        for attempt in range(1, self.cfg.infra_retries + 1):
            try:
                return fn()
            except (InfraError, llm_api.LLMError) as e:
                self.note(f"{self.name}: {what} failed ({e}); try {attempt}/{self.cfg.infra_retries}")
                if attempt == self.cfg.infra_retries:
                    raise InfraError(f"{what}: {e}") from e
                time.sleep(self.cfg.retry_wait_s * attempt)
        raise AssertionError("unreachable")

    # -- steps ---------------------------------------------------------------------------------------------------

    def call(self, messages: list[dict[str, str]], tag: str, seed: int) -> llm_api.Reply:
        if self.llm is None:
            self.llm = llm_api.connect(model=self.cfg.model, provider=self.cfg.provider, log=self.dir / "calls.jsonl")
        llm = self.llm
        with self.phase("llm"):
            return self.retried(
                "LLM call",
                lambda: llm.complete(
                    messages,
                    temperature=self.cfg.temperature,
                    seed=seed,
                    max_tokens=self.cfg.max_tokens,
                    reasoning_effort=self.cfg.reasoning_effort,
                    tag=tag,
                ),
            )

    def saved_call(
        self, it: pathlib.Path, attempt: int, messages: list[dict[str, str]], tag: str, seed: int
    ) -> dict[str, Any]:
        """The reply to one call, from ``iter<i>/call<attempt>.json`` when an interrupted run already got it (no call
        is made twice), else from the LLM, saved before anything else happens."""
        path = it / f"call{attempt}.json"
        if path.exists():
            saved = dict(json.loads(path.read_text()))
            self.timings["llm"] = self.timings.get("llm", 0.0) + float(saved["seconds"])
            self.note(f"{self.kernel.name}: {tag}: reusing the saved reply")
            return {**saved, "resumed": True}
        reply = self.call(messages, tag, seed)
        saved = {
            "text": reply.text,
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "reasoning_tokens": reply.reasoning_tokens,
            "cached_tokens": reply.cached_tokens,
            "reply_chars": len(reply.text),
            "reasoning_chars": len(reply.reasoning),
            "seconds": reply.seconds,
            "finish_reason": reply.finish_reason,
        }
        write_json(path, saved)
        return saved

    def saved_gpu(self, it: pathlib.Path, sha: str) -> tuple[str, float]:
        """The iteration's GPU job, from ``gpu.out`` and ``gpu.json`` when an interrupted run already ran it for this
        SHA, else a new job, saved as soon as it ends."""
        path = it / "gpu.json"
        if path.exists() and (it / "gpu.out").exists():
            saved = dict(json.loads(path.read_text()))
            if saved.get("sha") == sha:
                for name, seconds in saved.get("timings", {}).items():
                    self.timings[name] = self.timings.get(name, 0.0) + seconds
                self.note(f"{self.kernel.name}: {it.name}: reusing the saved GPU job")
                return (it / "gpu.out").read_text(), float(saved["seconds"])
        before = dict(self.timings)
        out, seconds = self.gpu(sha, self.cfg.steps)
        (it / "gpu.out").write_text(out)
        spent = {
            k: round(v - before.get(k, 0.0), 1) for k, v in self.timings.items() if k not in before or v != before[k]
        }
        write_json(path, {"sha": sha, "seconds": seconds, "timings": spent})
        return out, seconds

    def commit(self, file: pathlib.Path, i: int, message: str) -> str:
        """A commit on top of the base whose only change is ``file`` at the kernel's path; no checkout is touched.

        A private index (one per kernel, so workers never share one) is filled from the base, the file's blob replaces
        the kernel's entry, and ``commit-tree`` writes the commit. The ref keeps it alive through a gc until the
        campaign's re-measurement, which may need it days later."""
        with self.phase("commit"):
            return self.make_commit(file, i, message)

    def make_commit(self, file: pathlib.Path, i: int, message: str) -> str:
        git = ["git", "-C", str(self.cfg.repo)]
        index = self.dir / "git-index"
        env = {"GIT_INDEX_FILE": str(index)}
        try:
            self.shell.must([*git, "read-tree", self.cfg.base], env=env)
            blob = self.shell.must([*git, "hash-object", "-w", str(file)]).split()[-1]
            self.shell.must(
                [*git, "update-index", "--add", "--cacheinfo", f"100644,{blob},{self.kernel.rel_file}"], env=env
            )
            tree = self.shell.must([*git, "write-tree"], env=env).split()[-1]
        finally:
            index.unlink(missing_ok=True)
        # Dated like the base, so the same file always gives the same commit: a resumed iteration finds the SHA its
        # saved GPU job measured.
        date = self.shell.must([*git, "show", "-s", "--format=%cI", self.cfg.base]).strip()
        dated = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        sha = self.shell.must([*git, "commit-tree", tree, "-p", self.cfg.base, "-m", message], env=dated).split()[-1]
        self.shell.must([*git, "update-ref", f"{self.refs}/iter{i}", sha])
        return sha

    def sync(self, sha: str) -> None:
        checkout = shlex.quote(f"{self.env['PIPELINE_BATCHES']}/{self.slot}")
        clean = f"if [ -d {checkout}/.git ]; then git -C {checkout} reset -q --hard && git -C {checkout} clean -qfdx -e .venv; fi"
        with self.phase("sync"):
            self.retried("clean slot", lambda: self.ssh(clean))
            self.retried(
                "sync.sh",
                lambda: self.shell.must(["bash", str(self.cfg.tools / "sync.sh"), str(self.cfg.repo), self.slot, sha]),
            )

    def ssh(self, command: str) -> tuple[int, str]:
        code, out = self.shell.run(["ssh", "-o", "BatchMode=yes", self.env["PIPELINE_SSH"], command])
        if code == 255:
            raise InfraError(f"ssh failed: {out.strip()[-300:]}")
        return code, out

    def static_tests(self) -> tuple[bool, str]:
        checkout = f"{self.env['PIPELINE_BATCHES']}/{self.slot}"
        tests = " ".join(api_smoke.STATIC_TESTS)
        command = f"cd {shlex.quote(checkout)} && .venv/bin/python -m pytest -q -p no:cacheprovider {tests}"
        with self.phase("static_tests"):
            code, out = self.retried("static tests", lambda: self.ssh(command))
        if code not in (0, 1):  # pytest: 1 = tests failed (the kernel's fault); 2-5 or a shell error = the setup's
            raise InfraError(f"static tests exited {code}: {out.strip()[-300:]}")
        passed = code == 0 and bool(re.search(r"\bpassed\b", out)) and "failed" not in out
        return passed, out.strip()[-LOG_CHARS:]

    def gpu(self, sha: str, steps: Sequence[str]) -> tuple[str, float]:
        cmd = ["bash", str(self.cfg.tools / "gpu.sh"), "-t", str(self.cfg.minutes), self.slot, sha, self.kernel.name]
        started, submitted = time.monotonic(), time.time()
        with self.phase("gpu"):
            out = self.retried("gpu.sh", lambda: self.shell.must([*cmd, *steps]))
        finished = time.time()
        if hit := JOB_START.findall(out):  # the last job's start (an earlier try may have failed)
            start = int(hit[-1])
            self.timings["gpu_queue"] = self.timings.get("gpu_queue", 0.0) + max(0.0, start - submitted)
            self.timings["gpu_job"] = self.timings.get("gpu_job", 0.0) + max(0.0, finished - start)
        return out, time.monotonic() - started

    def roofline(self, sha: str) -> str:
        e = self.env
        command = (
            f"cd {shlex.quote(e['PIPELINE_BATCHES'] + '/' + self.slot)} && .venv/bin/python "
            f"{e['PIPELINE_TOOLS']}/roofline.py report {e['PIPELINE_LEDGER']}/{self.kernel.name}.jsonl "
            f"{self.kernel.name} --preset {self.cfg.target} --sha {sha[:12]}"
        )
        with self.phase("roofline"):
            code, out = self.retried("roofline report", lambda: self.ssh(command))
        table = "\n".join(line for line in out.splitlines() if line.startswith("|"))
        return table if code == 0 else ""

    # -- one iteration ------------------------------------------------------------------------------------------

    def iteration(self, i: int, base: list[dict[str, str]], done: list[dict[str, Any]]) -> dict[str, Any]:
        it = self.dir / f"iter{i}"
        it.mkdir(parents=True, exist_ok=True)
        messages = build_messages(base, self.kernel, done, self.cfg.iterations, self.cfg.target, self.cfg.report)
        record: dict[str, Any] = {"iteration": i, "kernel": self.kernel.name, "started": now(), "calls": []}
        record.update({k: v for k, v in (("runner", self.cfg.runner), ("tools_sha", self.cfg.tools_sha)) if v})
        wall = time.monotonic()
        self.timings = {}
        sha = ""
        code: str | None = None
        reply_text = ""
        for attempt in (0, 1):  # the second pass is the one free retry
            reply = self.saved_call(
                it,
                attempt,
                messages,
                f"{self.kernel.name} iter{i}" + (" retry" if attempt else ""),
                seed_for(self.kernel.name, i, attempt),
            )
            record["calls"].append({k: v for k, v in reply.items() if k != "text"})
            reply_text = reply["text"]
            (it / ("reply.md" if attempt == 0 else "reply-retry.md")).write_text(reply_text)
            code = llm_api.last_code_block(reply_text)
            if code is None:
                truncated = reply["finish_reason"] == "length"
                record.update(outcome="no_code", error="The reply had no ```python block.", truncated=truncated)
                retry_text = RETRY_TRUNCATED if truncated else RETRY_NO_CODE
            else:
                (it / "kernel.py").write_text(code.rstrip() + "\n")
                sha = self.commit(it / "kernel.py", i, f"Campaign {self.cfg.campaign}: {self.kernel.name} attempt {i}.")
                self.sync(sha)
                passed, output = self.static_tests()
                if passed:
                    record.pop("outcome", None)
                    record.pop("error", None)
                    break
                record.update(outcome="static_failed", error=output)
                retry_text = RETRY_STATIC.format(output=output)
            messages = [
                *messages,
                {"role": "assistant", "content": reply_text},
                {"role": "user", "content": retry_text},
            ]
        record.update(sha=sha, hypothesis=hypothesis_of(reply_text), code=(code.rstrip() + "\n") if code else "")
        record.setdefault("medians", {})
        if "outcome" not in record:
            out, seconds = self.saved_gpu(it, sha)
            rows = results_of(out)
            outcome, medians, error = classify(out, rows, self.cfg.target)
            record.update(outcome=outcome, medians=medians, error=error, gpu_seconds=round(seconds), results=rows)
            record["dtype"] = next((r.get("dtype") for r in rows if r.get("kind") == "harness"), None)
            record["step_seconds"] = step_seconds(out)
            record["ncu"] = ncu_summary(rows)
            if outcome == "validation_failed":
                manifest = api_smoke.kernel_dir(self.cfg.base_tree(), self.kernel.name) / f"{self.kernel.name}.yaml"
                record["offender"] = offender_note(error, manifest.read_text())
            if outcome == "ok":
                record["digest"] = digest_of(out)
                record["roofline"] = self.roofline(sha)
                cells = roofline_cells(record["roofline"])
                record.update(bound=cells.get("bound"), roof_pct=cells.get("% of roof"), roofline_cells=cells)
                missing = [k for k in ("digest", "roofline") if not record[k]]
                if missing:  # the prompt then says "(not available)": worth knowing, not worth stopping for
                    record["analysis_missing"] = missing
                    self.note(f"{self.kernel.name}: iter{i} ok but no {' or '.join(missing)} for the next prompt")
                (it / "digest.txt").write_text(record["digest"] + "\n")
                (it / "roofline.txt").write_text(record["roofline"] + "\n")
        record["timings"] = self.take_timings()
        record["wall_seconds"] = round(time.monotonic() - wall, 1)
        record["finished"] = now()
        write_json(it / "result.json", record)
        write_log(self.dir, self.kernel.name, self.kernel.dwarf, vars(self.cfg), [*done, record])
        self.saved()
        self.note(
            f"{self.kernel.name}: iter{i} {record['outcome']}"
            + (
                f" {self.cfg.target} {fmt_ms(record['medians'].get(self.cfg.target))} ms"
                if record["outcome"] == "ok"
                else ""
            )
        )
        return record

    def done_iterations(self) -> list[dict[str, Any]]:
        done = []
        for i in range(1, self.cfg.iterations + 1):
            path = self.dir / f"iter{i}" / "result.json"
            if not path.exists():
                break
            done.append(json.loads(path.read_text()))
        return done

    def measure(self, sha: str, run: str, label: str) -> dict[str, Any]:
        """docs/sample_sc_triton.md's measurement of one SHA (the best kernel, or our hand-guided file at the base) in a
        fresh job: ``report:<P>:<run>``, recorded in the cluster's canon.db under canon run ``run``."""
        size = self.cfg.report
        path = self.dir / f"{label}.json"
        if path.exists():
            saved = dict(json.loads(path.read_text()))
            if (saved.get("sha"), saved.get("size"), saved.get("canon_run")) == (sha, size, run):
                self.note(f"{self.kernel.name}: reusing the saved {label} measurement")
                out_path = self.dir / f"{label}.gpu.out"
                if "reps_ms" not in saved and out_path.exists():  # saved before the timed runs were kept
                    saved = {**report_samples(out_path.read_text()), **saved}
                return saved
        self.timings = {}
        self.sync(sha)
        out, seconds = self.gpu(sha, (f"report:{size}:{run}",))
        (self.dir / f"{label}.gpu.out").write_text(out)
        outcome, medians, error = classify(out, results_of(out), size)
        measured = {
            "sha": sha,
            "size": size,
            "canon_run": run,
            "outcome": outcome,
            "ms": medians.get(size) if outcome == "ok" else None,
            "error": error[-LOG_CHARS:],
            "gpu_seconds": round(seconds),
            "step_seconds": step_seconds(out),
            "timings": self.take_timings(),
            # The canon row's timed runs: median_ms is their median (CUDA events), ms the harness's printed median
            # (host timer around each synchronized call), the number the iterations rank by.
            **(report_samples(out) if outcome == "ok" else job_facts(out)),
        }
        write_json(path, measured)
        self.saved()
        return measured

    # -- the whole kernel ---------------------------------------------------------------------------------------

    def run(self) -> dict[str, Any] | None:
        """Every remaining iteration, then the re-measurements and summary.json. None if stopped before the end."""
        summary_path = self.dir / "summary.json"
        if summary_path.exists():
            return dict(json.loads(summary_path.read_text()))
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            tree = self.cfg.base_tree()
            self.kernel = describe(tree, self.name)
            base = campaign_prompt(tree, self.kernel.name)
            done = self.done_iterations()
            for i in range(len(done) + 1, self.cfg.iterations + 1):
                if self.stop():
                    return None
                done.append(self.iteration(i, base, done))
            if self.stop():
                return None
            ok = [r for r in done if r["outcome"] == "ok"]
            best = min(ok, key=lambda r: r["medians"][self.cfg.target]) if ok else None
            report = self.measure(best["sha"], f"api-{self.cfg.campaign}", "report") if best else None
            reference = None
            if self.kernel.has_ours:  # our hand-guided file is the base itself
                reference = self.measure(self.cfg.base, f"api-{self.cfg.campaign}-ours", "reference")
        except InfraError as e:
            write_json(self.dir / "state.json", {"status": "infra_error", "error": str(e), "time": now()})
            self.note(f"{self.name}: infra_error ({e})")
            return None
        first = done[0] if done else None
        summary = {
            "kernel": self.kernel.name,
            "dwarf": self.kernel.dwarf,
            "dtype": next((r.get("dtype") for r in done if r.get("dtype")), None),
            "had_ours": self.kernel.has_ours,
            "outcomes": [r["outcome"] for r in done],
            "first_ok": next((r["iteration"] for r in done if r["outcome"] == "ok"), None),
            "best_iteration": best["iteration"] if best else None,
            "best_sha": best["sha"] if best else None,
            "best_file": f"iter{best['iteration']}/kernel.py" if best else None,
            "target": self.cfg.target,
            "iter1_ms": first["medians"].get(self.cfg.target) if first and first["outcome"] == "ok" else None,
            "best_ms": best["medians"][self.cfg.target] if best else None,
            "best_S_ms": best["medians"].get("S") if best else None,
            "iter1_bound": first.get("bound") if first else None,
            "iter1_roof_pct": first.get("roof_pct") if first else None,
            "best_bound": best.get("bound") if best else None,
            "best_roof_pct": best.get("roof_pct") if best else None,
            "report": report,
            "reference": reference,
            "comparison": compare(report, reference),
            "prompt_tokens": sum(c["prompt_tokens"] for r in done for c in r["calls"]),
            "completion_tokens": sum(c["completion_tokens"] for r in done for c in r["calls"]),
            "reasoning_tokens": sum(c.get("reasoning_tokens") or 0 for r in done for c in r["calls"]),
            "cached_tokens": sum(c.get("cached_tokens") or 0 for r in done for c in r["calls"]),
            "llm_calls": sum(len(r["calls"]) for r in done),
            "llm_seconds": round(sum(c["seconds"] for r in done for c in r["calls"])),
            "truncated_replies": sum(1 for r in done for c in r["calls"] if c["finish_reason"] == "length"),
            "gpu_seconds": sum(int(r.get("gpu_seconds") or 0) for r in done),
            "timings": total_timings([*done, *(m for m in (report, reference) if m)]),
            "wall_seconds": round(sum(r.get("wall_seconds") or 0 for r in done)),
            "refs": self.refs,
            "finished": now(),
        }
        write_json(summary_path, summary)
        write_log(self.dir, self.kernel.name, self.kernel.dwarf, vars(self.cfg), done, summary)
        (self.dir / "state.json").unlink(missing_ok=True)
        return summary


def total_timings(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    total: dict[str, float] = {}
    for record in records:
        for name, seconds in (record.get("timings") or {}).items():
            total[name] = round(total.get(name, 0.0) + seconds, 1)
    return total


def cell(value: object) -> str:
    return "-" if value is None or value == "" else str(value).replace("|", "/")


PHASES = ("llm", "commit", "sync", "static_tests", "gpu_queue", "gpu_job", "roofline")


def write_log(
    folder: pathlib.Path,
    kernel: str,
    dwarf: str,
    settings: Mapping[str, Any],
    done: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any] | None = None,
) -> None:
    """``log.md``: everything about this kernel's run in one readable page, rewritten after every iteration. The same
    numbers are in each ``iter<i>/result.json``; ``api_campaign.py summarize`` collects them in ``iterations.csv``."""
    t, cfg = settings.get("target", TARGET), settings
    lines = [
        f"# {kernel} ({dwarf}), campaign {cfg.get('campaign')}",
        "",
        f"Model `{cfg.get('model')}`, effort `{cfg.get('reasoning_effort')}`, max tokens {cfg.get('max_tokens')}, "
        f"temperature {cfg.get('temperature')}. Base `{str(cfg.get('base'))[:12]}`. Iterations timed at {t}, reported "
        f"at {cfg.get('report', REPORT)}.",
        "",
        "## Iterations",
        "",
        f"| it | outcome | S ms | {t} ms | bound | % of roof | prompt tok | completion tok | reasoning tok | calls | "
        "LLM s | sync s | static s | queue s | job s | wall s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in done:
        calls, tm = r.get("calls") or [], r.get("timings") or {}
        lines.append(
            "| "
            + " | ".join(
                cell(v)
                for v in (
                    r["iteration"],
                    r["outcome"],
                    fmt_ms(r["medians"].get("S")),
                    fmt_ms(r["medians"].get(t)),
                    r.get("bound"),
                    r.get("roof_pct"),
                    sum(c["prompt_tokens"] for c in calls),
                    sum(c["completion_tokens"] for c in calls),
                    sum(c.get("reasoning_tokens") or 0 for c in calls) or None,
                    len(calls),
                    round(sum(c["seconds"] for c in calls)),
                    tm.get("sync"),
                    tm.get("static_tests"),
                    tm.get("gpu_queue"),
                    tm.get("gpu_job"),
                    r.get("wall_seconds"),
                )
            )
            + " |"
        )
    for r in done:
        lines += ["", f"## Iteration {r['iteration']}: {r['outcome']}", ""]
        lines.append(f"- **Hypothesis:** {r.get('hypothesis') or '(none)'}")
        lines.append(f"- **Commit:** `{(r.get('sha') or '-')[:12]}`, code in `iter{r['iteration']}/kernel.py`")
        for n, c in enumerate(r.get("calls") or [], 1):
            lines.append(
                f"- **Call {n}:** {c['prompt_tokens']} prompt tokens ({c.get('cached_tokens') or 0} cached), "
                f"{c['completion_tokens']} completion tokens ({c.get('reasoning_tokens') or 0} reasoning), "
                f"{c['seconds']:.0f} s, finish `{c['finish_reason']}`"
            )
        tm = r.get("timings") or {}
        lines.append("- **Time (s):** " + ", ".join(f"{k} {tm[k]}" for k in PHASES if k in tm))
        if r.get("step_seconds"):
            lines.append("- **GPU steps (s):** " + ", ".join(f"{k} {v}" for k, v in r["step_seconds"].items()))
        if ncu := r.get("ncu"):
            flops = sum((ncu.get("flops") or {}).values())
            lines.append(
                f"- **ncu at {t}:** kernel time {fmt_ms(ncu.get('kernel_time_ms'))} ms over {ncu.get('launch_count')} "
                f"launches; DRAM read {ncu.get('dram_read_MB') or 0:.0f} MB, write {ncu.get('dram_write_MB') or 0:.0f} MB; "
                f"L2 {ncu.get('l2_MB') or 0:.0f} MB; {flops / 1e9:.2f} GFLOP"
            )
            for launch in ncu.get("launches") or []:
                lines.append(
                    f"  - `{launch.get('name')}` {fmt_ms(launch.get('time_ms'))} ms, DRAM {cell(launch.get('dram_pct'))}%, "
                    f"SM {cell(launch.get('sm_pct'))}%, {cell(launch.get('regs'))} registers, "
                    f"{cell(launch.get('warps_active_pct'))}% warps active"
                )
        if r.get("roofline"):
            lines += ["", f"Roofline at {t}:", "", r["roofline"]]
        if r.get("digest"):
            lines += [
                "",
                "<details><summary>ncu-full digest</summary>",
                "",
                "```text",
                r["digest"],
                "```",
                "</details>",
            ]
        if r.get("error"):
            lines += ["", "Error:", "", "```text", str(r["error"])[-2000:], "```"]
    if summary is not None:
        lines += ["", "## Result", ""]
        lines.append(
            f"- **Best:** iteration {cell(summary.get('best_iteration'))}, {t} {fmt_ms(summary.get('best_ms'))} ms"
        )
        for label in ("report", "reference"):
            m = summary.get(label)
            if m:
                ci = (
                    f"; median of {m['n']} CUDA-event runs {fmt_ms(m.get('median_ms'))} ms, "
                    f"{m['ci_level']:.1%} CI {fmt_ms(m.get('ci_low_ms'))}-{fmt_ms(m.get('ci_high_ms'))} ms"
                    if m.get("n")
                    else ""
                )
                lines.append(
                    f"- **{label.capitalize()} ({m.get('canon_run')}):** {m.get('outcome')}, {m.get('size')} "
                    f"{fmt_ms(m.get('ms'))} ms{ci}, {m.get('gpu_seconds')} s of GPU job"
                )
        if c := summary.get("comparison"):
            lines.append(
                f"- **LLM vs ours:** {c['verdict']}, speedup {c['speedup']:.2f}x "
                f"({c['speedup_low']:.2f}-{c['speedup_high']:.2f} from the intervals), Mann-Whitney p "
                f"{c['mann_whitney_p']:.2g} (runs within one job each)"
            )
        # Summaries written before the logging (the trial of 2026-12-06) lack some totals: count them from the records.
        calls = summary.get("llm_calls") or sum(len(r.get("calls") or []) for r in done)
        wall = summary.get("wall_seconds") or round(sum(r.get("wall_seconds") or 0 for r in done)) or "-"
        lines.append(
            f"- **Totals:** {calls} calls, {summary.get('prompt_tokens')} prompt and "
            f"{summary.get('completion_tokens')} completion tokens, LLM {summary.get('llm_seconds')} s, GPU "
            f"{summary.get('gpu_seconds')} s, wall {wall} s"
        )
        if summary.get("timings"):
            lines.append("- **Time by phase (s):** " + ", ".join(f"{k} {v}" for k, v in summary["timings"].items()))
    (folder / "log.md").write_text("\n".join(lines) + "\n")


def run_kernel(
    cfg: Config,
    kernel: str,
    slot: str,
    *,
    stop: Callable[[], bool] = lambda: False,
    note: Callable[[str], None] = lambda _: None,
    saved: Callable[[], None] = lambda: None,
) -> dict[str, Any] | None:
    """One kernel's whole campaign in one worker's slot; see the module docstring."""
    return Runner(cfg, kernel, slot, stop=stop, note=note, saved=saved).run()
