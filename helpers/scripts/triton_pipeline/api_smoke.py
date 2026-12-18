# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One-shot smoke test of the API integration: one LLM call writes one Triton kernel, the pipeline measures it.

Run LOCALLY from the main checkout (it needs site.env, as sync.sh and gpu.sh do):

    uv run --no-project --python 3.12 helpers/scripts/triton_pipeline/api_smoke.py \
        --model CSCS-Inference/zai-org/GLM-5.3 --kernel atax

This tests the path, not the model and not the experiment: one call, no retry of a bad kernel, no tuning loop.
The model gets no tools and no cluster access. Everything else is plain code and the pipeline's own scripts, unchanged:

1. Make a worktree on branch ``triton-<batch>`` from ``--base`` (default origin/main) and refuse a kernel that
   already has a ``*_triton.py`` there.
2. Build the prompt (``build_prompt``): the rules sections of ``.claude/agents/kernel-implementer.md`` (library rule,
   graded sizes, no state between calls, target hardware, the fp scalar pitfall, precision), docs/triton_authoring.md,
   the Triton helpers module, our laplacian pilot as the conventions example, and the kernel's manifest, input
   initializer and NumPy reference. This prompt exists only for the smoke test; the experiment's prompt is Emre's.
3. One ``llm_api`` call, streamed to the terminal as it arrives (``--quiet`` turns that off; a connection silent for
   two minutes fails); the request and reply go to the JSONL log. The last ```python block becomes
   ``<module>_triton.py``, committed as "Add a Triton baseline for <kernel>." (the pipeline's message).
4. ``sync.sh`` the commit, run the two static tests (module state, library rule) in the cluster checkout on the
   login node, then ``gpu.sh <batch> <sha> <kernel> S preset:M`` (``--steps`` to change).
5. Only with an ``ncu:<P>`` step in ``--steps``, ``roofline.py report`` on the kernel's ledger at that preset: one row per SHA, so this
   kernel sits beside every earlier version of the same kernel (other models' runs, our hand-written baseline) with
   its bound and % of roof. ``--flops`` passes the useful-FLOP formula through.

Exit codes: 0 every harness step validated, 1 the kernel failed (no code block, a static test, validation),
2 the call or a tool failed (LLMError, sync.sh, ssh). A summary row goes to the log as ``{"tag": "summary", ...}``.
"""

import argparse
import datetime
import json
import pathlib
import re
import shlex
import subprocess
import sys
from collections.abc import Sequence

# A sibling tool: this folder is on sys.path when the tools run as scripts (tests load it into sys.modules).
import llm_api

HERE = pathlib.Path(__file__).resolve().parent

SC = pathlib.PurePosixPath("hpcagent_bench/benchmarks/scientific_computing")
PILOT = SC / "structured_grids/laplacian_stencil_3d/laplacian_stencil_3d_triton.py"
#: The conventions example when the kernel being written is the pilot itself (the API campaign regenerates it).
PILOT_FALLBACK = SC / "structured_grids/jacobi_2d/jacobi_2d_triton.py"
HELPERS = pathlib.PurePosixPath("hpcagent_bench/support/helpers/triton_utilities.py")
AUTHORING = pathlib.PurePosixPath("docs/triton_authoring.md")
AGENT = pathlib.PurePosixPath(".claude/agents/kernel-implementer.md")
#: The paragraphs of kernel-implementer.md that carry the kernel rules (by their first words), plus one whole section.
RULE_PARAGRAPHS = (
    "Library rules",
    "**Graded sizes only.**",
    "**NO STATE BETWEEN CALLS",
    "Triton pitfall",
    "Precision:",
)
RULE_SECTION = "## Target hardware"
STATIC_TESTS = ("tests/test_triton_module_state.py", "tests/test_triton_library_rule.py")

SYSTEM = """You write one hand-written Triton module for HPCAgent-Bench v1.0.5. You have no tools: everything you \
get is in the user message. Reply with the complete module in one ```python block; the last such block in your \
reply is saved as the file, unchanged, and measured on the GPU named below. The rules below are not negotiable.

{rules}"""

USER = """Write `{module}_triton.py` for the kernel `{kernel}` (folder `{kdir}`).

Contract: implement the NumPy reference below in Triton. Keep its entry point name, argument names, output \
semantics (write outputs in place, or return them in the manifest's output order), dtypes and tolerances. \
Accumulate in fp32 for fp16/bf16/fp8 inputs (fp64 for fp64). Write it from the reference and manifest only.

## How the harness calls a Triton module (docs/triton_authoring.md)

{authoring}

## The shared helpers you may import (`{helpers_path}`)

```python
{helpers}
```

## Our conventions, by example: another kernel's module (`{pilot_path}`)

```python
{pilot}
```

## The kernel: manifest `{kernel}.yaml`

```yaml
{manifest}
```

## Its input initializer `{kernel}.py`

```python
{init}
```

## Its NumPy reference `{module}_numpy.py`

```python
{reference}
```
"""


class SmokeError(Exception):
    """A tool or git step failed: the path is broken, not the kernel."""


def rules(agent_md: str) -> str:
    """The kernel rules from kernel-implementer.md, in its order; raises if a paragraph went missing."""
    paragraphs = re.split(r"\n\s*\n", agent_md)
    kept: list[str] = []
    in_section = False
    found = set()
    for para in paragraphs:
        if para.startswith("## "):
            in_section = para.startswith(RULE_SECTION)
            if in_section:
                found.add(RULE_SECTION)
        start = next((p for p in RULE_PARAGRAPHS if para.startswith(p)), None)
        if start:
            found.add(start)
        if in_section or start:
            kept.append(para.strip())
    missing = [p for p in (*RULE_PARAGRAPHS, RULE_SECTION) if p not in found]
    if missing:
        raise SmokeError(f"kernel-implementer.md no longer has these rule paragraphs: {missing}")
    return "\n\n".join(kept)


def kernel_dir(repo: pathlib.Path, kernel: str) -> pathlib.Path:
    # By the manifest, not the folder name: boris_push/ holds warpx_boris_push.yaml, gemm/ holds gemm_long_k.yaml.
    hits = [p.parent for p in (repo / SC).glob(f"*/*/{kernel}.yaml")]
    if len(hits) != 1:
        raise SmokeError(f"kernel {kernel}: expected one folder under {SC}, found {len(hits)}")
    return hits[0]


def module_name(kdir: pathlib.Path) -> str:
    """The module stem, from the NumPy reference's file name (a renamed kernel keeps its old module name)."""
    refs = sorted(kdir.glob("*_numpy.py"))
    if len(refs) != 1:
        raise SmokeError(f"{kdir.name}: expected one *_numpy.py, found {len(refs)}")
    return refs[0].name.removesuffix("_numpy.py")


def initializer(kdir: pathlib.Path, module: str) -> str:
    """The input initializer ``<module>.py`` (its stem is the module name, not the kernel's folder name). A kernel
    without one has its inputs filled by the harness from the manifest's ``args``."""
    path = kdir / f"{module}.py"
    if path.exists():
        return path.read_text().strip()
    return "# (no initializer: the harness fills the arguments the manifest lists under `args`)"


def pilot_for(kernel: str) -> pathlib.PurePosixPath:
    """The conventions example for a kernel: never the kernel's own file."""
    return PILOT_FALLBACK if PILOT.name == f"{kernel}_triton.py" else PILOT


def prompt_fields(repo: pathlib.Path, kernel: str) -> dict[str, str]:
    """USER's fields for one kernel (the API campaign arranges the same fields in another order)."""
    kdir = kernel_dir(repo, kernel)
    module = module_name(kdir)
    pilot = pilot_for(kernel)
    return dict(
        module=module,
        kernel=kernel,
        kdir=kdir.relative_to(repo).as_posix(),
        authoring=(repo / AUTHORING).read_text().strip(),
        helpers_path=str(HELPERS),
        helpers=(repo / HELPERS).read_text().strip(),
        pilot_path=str(pilot),
        pilot=(repo / pilot).read_text().strip(),
        manifest=(kdir / f"{kernel}.yaml").read_text().strip(),
        init=initializer(kdir, module),
        reference=(kdir / f"{module}_numpy.py").read_text().strip(),
    )


def system_message(repo: pathlib.Path) -> str:
    return SYSTEM.format(rules=rules((repo / AGENT).read_text()))


def build_prompt(repo: pathlib.Path, kernel: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_message(repo)},
        {"role": "user", "content": USER.format(**prompt_fields(repo, kernel))},
    ]


def run(cmd: Sequence[str], *, cwd: pathlib.Path | None = None, check: bool = True) -> str:
    """Run a command, echo its output, return it; a failure with check=True is a SmokeError."""
    print(f"$ {shlex.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(proc.stdout, end="", flush=True)
    if check and proc.returncode != 0:
        raise SmokeError(f"{shlex.join(cmd)} exited {proc.returncode}")
    return proc.stdout


def site(tools: pathlib.Path) -> dict[str, str]:
    """PIPELINE_* from site.sh, the way every pipeline script reads them."""
    out = run(["bash", "-c", f"source {shlex.quote(str(tools / 'site.sh'))} && env"])
    return dict(line.split("=", 1) for line in out.splitlines() if line.startswith("PIPELINE_") and "=" in line)


def make_worktree(repo: pathlib.Path, worktree: pathlib.Path, branch: str, base: str) -> None:
    if worktree.exists():
        raise SmokeError(f"{worktree} exists: pick another --batch or remove it")
    run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", branch, str(worktree), base])


def results(output: str) -> list[dict[str, object]]:
    return [json.loads(line.removeprefix("RESULT ")) for line in output.splitlines() if line.startswith("RESULT {")]


def log_row(path: pathlib.Path, row: dict[str, object]) -> None:
    with path.open("a") as f:
        f.write(json.dumps({"time": datetime.datetime.now(datetime.UTC).isoformat(), **row}) + "\n")


def smoke(args: argparse.Namespace) -> int:
    repo = pathlib.Path(args.repo or run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"]).strip())
    batch = args.batch or f"api-smoke-{args.kernel}-{datetime.datetime.now():%Y%m%d-%H%M}"
    worktree = pathlib.Path(args.worktree or repo.parent / "worktrees" / batch).resolve()
    log = pathlib.Path(args.log or worktree.parent / f"{batch}.calls.jsonl").resolve()
    tools = pathlib.Path(args.tools or HERE)
    summary: dict[str, object] = {"tag": "summary", "batch": batch, "kernel": args.kernel, "model": args.model}

    def finish(code: int, outcome: str) -> int:
        summary["outcome"] = outcome
        log.parent.mkdir(parents=True, exist_ok=True)
        log_row(log, summary)
        print(f"\n{outcome}\nlog: {log}")
        return code

    try:
        env = site(tools)
        make_worktree(repo, worktree, f"triton-{batch}", args.base)
        kdir = kernel_dir(worktree, args.kernel)
        target = kdir / f"{module_name(kdir)}_triton.py"
        if target.exists():
            raise SmokeError(f"{target.relative_to(worktree)} already exists on {args.base}: pick an open kernel")
        messages = build_prompt(worktree, args.kernel)
        llm = llm_api.connect(model=args.model, provider=args.provider, log=log)
        print(f"calling {llm.model} via {llm.provider.name} ({sum(len(m['content']) for m in messages)} chars)")
        reply = llm.complete(
            messages,
            temperature=args.temperature,
            seed=args.seed,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            tag="smoke-kernel",
            extra=json.loads(args.extra) if args.extra else None,
            stream=None if args.quiet else lambda piece: print(piece, end="", flush=True),
        )
        print()
        summary.update(
            finish_reason=reply.finish_reason,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            seconds=round(reply.seconds, 1),
        )
        print(f"{reply.prompt_tokens}+{reply.completion_tokens} tokens, {reply.seconds:.1f} s, {reply.finish_reason}")
        if reply.finish_reason == "length":  # a cut-off reply may end in a half-written draft block
            return finish(1, f"FAILED: the reply hit --max-tokens {args.max_tokens} before it finished")
        code = llm_api.last_code_block(reply.text)
        if code is None:
            return finish(1, "FAILED: the reply has no ```python block")
        target.write_text(code.rstrip() + "\n")
        rel = target.relative_to(worktree).as_posix()
        run(["git", "-C", str(worktree), "add", rel])
        message = f"Add a Triton baseline for {args.kernel}."
        run(["git", "-C", str(worktree), "commit", "-q", "--no-verify", "-m", message])
        sha = run(["git", "-C", str(worktree), "rev-parse", "HEAD"]).strip()
        summary.update(sha=sha, file=rel)
        run(["bash", str(tools / "sync.sh"), str(worktree), batch, sha])
        checkout = f"{env['PIPELINE_BATCHES']}/{batch}"
        static = (
            f"cd {shlex.quote(checkout)} && .venv/bin/python -m pytest -q -p no:cacheprovider {' '.join(STATIC_TESTS)}"
        )
        out = run(["ssh", "-o", "BatchMode=yes", env["PIPELINE_SSH"], static], check=False)
        summary["static_tests"] = "passed" if re.search(r"\bpassed\b", out) and "failed" not in out else "failed"
        if summary["static_tests"] != "passed":
            return finish(1, "FAILED: a static test (module state or library rule) refused the kernel")
        gpu = ["bash", str(tools / "gpu.sh"), "-t", str(args.minutes), batch, sha, args.kernel, *args.steps]
        rows = results(run(gpu))
        summary["results"] = rows
        harness = [r for r in rows if r.get("kind") == "harness"]
        if not harness:
            return finish(2, "ERROR: gpu.sh printed no harness RESULT row")
        for r in harness:
            print(f"  {r['preset']:>3} {r['dtype']}: {r['status']} {r.get('median_ms')} ms {r.get('reason') or ''}")
        ncu = [step.split(":")[1] for step in args.steps if step.startswith("ncu:")]
        if ncu:
            report = (
                f"{env['PIPELINE_TOOLS']}/roofline.py report {env['PIPELINE_LEDGER']}/{args.kernel}.jsonl {args.kernel}"
            )
            report += f" --preset {ncu[0]}" + (f" --flops {shlex.quote(args.flops)}" if args.flops else "")
            remote = f"cd {shlex.quote(checkout)} && .venv/bin/python {report}"
            summary["roofline"] = run(["ssh", "-o", "BatchMode=yes", env["PIPELINE_SSH"], remote], check=False)
        if all(r.get("status") == "SUCCESS" for r in harness):
            return finish(0, f"OK: {args.kernel} from {args.model} validated at {', '.join(args.steps)}")
        return finish(1, "FAILED: the kernel did not validate")
    except (llm_api.LLMError, SmokeError) as e:
        return finish(2, f"ERROR: {e}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", help="model id (default PIPELINE_AGENT_MODEL)")
    p.add_argument("--provider", help="provider from providers.toml (default PIPELINE_AGENT_PROVIDER or its default)")
    p.add_argument("--kernel", required=True, help="an open kernel (todo.sh lists them), e.g. atax")
    p.add_argument("--batch", help="batch name (default api-smoke-<kernel>-<time>); branch triton-<batch>")
    p.add_argument("--base", default="origin/main", help="commit the worktree starts from (default origin/main)")
    p.add_argument("--worktree", help="default <repo parent>/worktrees/<batch>")
    p.add_argument("--log", help="JSONL log of the call and the summary (default beside the worktree)")
    p.add_argument(
        "--steps",
        nargs="+",
        default=["S", "preset:M"],
        help="gpu.sh steps (default S preset:M; add ncu:M for the roofline report)",
    )
    p.add_argument("--flops", help="useful FLOPs per call over the preset parameters, e.g. '4*N**2 + 3*N' (roofline)")
    p.add_argument("--minutes", type=int, default=5, help="gpu.sh -t (default 5)")
    p.add_argument("--temperature", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--max-tokens", type=int, default=32000)
    p.add_argument(
        "--reasoning-effort",
        help="for reasoning models; the values depend on the model (GLM: low/medium/high; DeepSeek V4.1: low/high/xhigh/max)",
    )
    p.add_argument("--quiet", action="store_true", help="do not stream the reply to the terminal")
    p.add_argument(
        "--extra",
        help='JSON merged into the request, e.g. \'{"chat_template_kwargs": {"enable_thinking": false}}\'',
    )
    # Tests only: another main checkout, and a folder with stand-ins for site.sh, sync.sh and gpu.sh.
    p.add_argument("--repo", help=argparse.SUPPRESS)
    p.add_argument("--tools", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    return smoke(args)


if __name__ == "__main__":
    sys.exit(main())
