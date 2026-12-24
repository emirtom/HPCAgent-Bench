# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# /// script
# requires-python = ">=3.12"
# dependencies = ["psycopg[binary]>=3.2"]  # only --db, db-sync and release use it (campaign_db.py)
# ///
"""The API campaign: ``api_loop.py``'s five iterations for every kernel the student cluster can run, a few at a time.

Run LOCALLY from the main checkout (it needs site.env and an API key, as api_smoke.py does)::

    T=helpers/scripts/triton_pipeline
    uv run --no-project --python 3.12 $T/api_campaign.py select  --campaign c1     # writes kernels.txt: review it
    uv run --no-project --python 3.12 $T/api_campaign.py run     --campaign c1 --model <id> [--workers 3]
    uv run --no-project --python 3.12 $T/api_campaign.py status  --campaign c1
    uv run --no-project --python 3.12 $T/api_campaign.py summarize --campaign c1  # writes summary.csv
    uv run --no-project --python 3.12 $T/api_campaign.py db-sync --campaign c1    # uploads the folder to the database
    uv run --no-project --python 3.12 $T/api_campaign.py release --campaign c1    # frees your unfinished kernels
    uv run --no-project --python 3.12 $T/api_campaign.py check --campaign c1      # can this machine run it?

The campaign folder is ``$PIPELINE_RESULTS/api-campaign/<campaign>`` (``--results`` to change). ``select`` takes
every kernel without our Triton file and every kernel with one (regenerated from scratch for comparison), drops those
whose NumPy reference does BLAS work (the student cluster has no OpenBLAS) and those with sparse inputs (probe.py and
ncu cannot profile them), and orders the rest dwarf by dwarf in turn. ``run`` records its settings in campaign.json
on the first call and refuses different ones later, so a campaign is one model and one setting; rerunning it resumes:
finished kernels are skipped, a partial kernel continues at its next iteration, and kernels that stopped on an
infrastructure error are tried again. Worker ``k`` measures in its own cluster checkout ``<campaign>-w<k>``, so
``--workers 3`` (the most allowed) submits at most three GPU jobs, the cluster's limit per student; it runs one at a
time and queues the rest, so the workers overlap their LLM calls with another worker's job. A job started by hand
meanwhile makes gpu.sh wait while the submit limit is reached. Touch
``STOP`` in the campaign folder (or press Ctrl-C once) to stop after the current iterations; nothing is lost.
Nothing is pushed or merged, and no checkout, branch or worktree is made: each attempt is a file in the campaign
folder, and the commit the cluster measures it at is pinned by the ref ``refs/campaign/<campaign>/<kernel>/iter<i>``.
The prompt's files come from ``base-tree/``, an export of the base commit made once per campaign.

With ``--db`` the campaign is shared through a PostgreSQL database (campaign_db.py; ``CAMPAIGN_DATABASE_URL`` in
keys.env): every iteration is uploaded as it is written, and kernels come from the database's queue instead of
kernels.txt, so several people run one campaign from their own machines and accounts, each kernel once. The first
``run --db`` records the campaign's settings and kernels there; anyone else's ``run --db --campaign <name>`` takes
them from the database (kernels.txt and campaign.json are written from it) and refuses other settings or prompts.
"""

import argparse
import concurrent.futures
import csv
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# Sibling tools: this folder is on sys.path when they run as scripts (tests load them into sys.modules).
import api_loop
import api_smoke
import campaign_db
import llm_api

HERE = pathlib.Path(__file__).resolve().parent

#: NumPy references that do linear algebra through BLAS, as /triton-batch reads them.
BLAS = re.compile(r"^(?!\s*@).*(\s@\s|@=|\bnp\.dot\b|\bmatmul\b|\blinalg\b|\beinsum\b)", re.M)
#: Manifests with sparse inputs declare their formats in a top-level ``layouts:`` section (docs/sparse_abi.md).
SPARSE = re.compile(r"^layouts:", re.M)
SETTINGS = (
    "base",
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
    "version",
    "independent",
    "no_profile",
    "no_knowledge",
    "errors_only",
)
SUMMARY_COLUMNS = (
    "dwarf",
    "kernel",
    "dtype",
    "had_ours",
    "status",
    "outcomes",
    "first_ok",
    "best_iteration",
    "target",
    "iter1_ms",
    "best_ms",
    "speedup_best_vs_iter1",
    "report_size",
    "report_ms",
    "reference_report_size",
    "reference_report_ms",
    "speedup_report_vs_reference",
    "iter1_bound",
    "iter1_roof_pct",
    "best_bound",
    "best_roof_pct",
    "prompt_tokens",
    "completion_tokens",
    "llm_seconds",
    "gpu_seconds",
    "best_file",
    "truncated_replies",
    "reasoning_tokens",
    "cached_tokens",
    "llm_calls",
    "wall_seconds",
)
#: iterations.csv: one row per iteration of every kernel, every number its result.json holds.
ITERATION_COLUMNS = (
    "kernel",
    "iteration",
    "outcome",
    "sha",
    "S_ms",
    "target",
    "target_ms",
    "bound",
    "roof_pct",
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "truncated",
    *(f"{phase}_s" for phase in api_loop.PHASES),
    "gpu_seconds",
    "wall_seconds",
    "steps_s",
    "ncu_kernel_ms",
    "ncu_launches",
    "dram_read_MB",
    "dram_write_MB",
    "l2_MB",
    "gflop",
    "top_launch",
    "top_dram_pct",
    "top_sm_pct",
    "top_regs",
    "hypothesis",
)
#: The student cluster's QOS (``sacctmgr show qos etomrukcu-dphpc``, 2026-12-06): 1 running and 3 submitted jobs per
#: user (MaxSubmitJobsPU=3, DenyOnLimit). Each worker has at most one job, so more than 3 workers only wait in gpu.sh.
MAX_WORKERS = 3
#: Seconds between tries when the database refuses a claim; after the last a worker stops.
CLAIM_WAITS = (15.0, 60.0, 300.0)
#: Kernels in a row that stop on an infrastructure error before the campaign pauses (an outage, not a kernel).
INFRA_PAUSE = 3


def preflight(tools: pathlib.Path) -> str | None:
    """None when the cluster has this branch's tools (deploy_tools.sh), else what is missing."""
    env = api_loop.site_env(tools)
    t = env["PIPELINE_TOOLS"]
    check = (
        f"grep -q PIPELINE_STOP_ON_FAIL {t}/gpu_run.sh && grep -q 'report:\\*)' {t}/gpu_run.sh && "
        f"grep -q 'CANON ' {t}/gpu_run.sh && grep -q '^gpu_state()' {t}/gpu_run.sh && "
        f"grep -q -- '--sha' {t}/roofline.py && echo PREFLIGHT OK"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", env["PIPELINE_SSH"], check], capture_output=True, text=True, check=False
    )
    if "PREFLIGHT OK" in proc.stdout:
        return None
    if proc.returncode == 255:
        return f"ssh {env['PIPELINE_SSH']} failed: {proc.stderr.strip()[-200:]}"
    return f"{t} has older gpu_run.sh or roofline.py: run deploy_tools.sh from this branch"


def repo_root() -> pathlib.Path:
    out = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return pathlib.Path(out.stdout.strip())


def campaign_dir(args: argparse.Namespace, tools: pathlib.Path) -> pathlib.Path:
    if args.results:
        return pathlib.Path(args.results).resolve() / str(args.campaign)
    env = api_loop.site_env(tools)
    return pathlib.Path(env["PIPELINE_RESULTS"]).expanduser() / "api-campaign" / str(args.campaign)


def todo(repo: pathlib.Path, tools: pathlib.Path, *flags: str) -> list[tuple[str, str]]:
    out = subprocess.run(["bash", str(tools / "todo.sh"), *flags], capture_output=True, text=True, check=True, cwd=repo)
    return [(f[0], f[1]) for f in (line.split() for line in out.stdout.splitlines()) if len(f) >= 2]


def skip_reason(repo: pathlib.Path, kernel: str) -> str | None:
    """Why the student cluster cannot run this kernel through the pipeline today, or None."""
    kdir = api_smoke.kernel_dir(repo, kernel)
    if SPARSE.search((kdir / f"{kernel}.yaml").read_text()):
        return "sparse inputs"
    if any(BLAS.search(p.read_text()) for p in kdir.glob("*_numpy.py")):
        return "BLAS in the NumPy reference"
    return None


def interleave(kernels: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Take one kernel from each dwarf in turn, so a campaign stopped early still covers every dwarf."""
    by_dwarf: dict[str, list[tuple[str, str, str]]] = {}
    for item in kernels:
        by_dwarf.setdefault(item[0], []).append(item)
    out = []
    while any(by_dwarf.values()):
        for dwarf in sorted(by_dwarf):
            if by_dwarf[dwarf]:
                out.append(by_dwarf[dwarf].pop(0))
    return out


def cmd_select(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    kept: list[tuple[str, str, str]] = []
    skipped: list[str] = []
    for flags, label in ((("--all",), "open"), (("--done",), "ours")):
        for dwarf, kernel in todo(repo, tools, *flags):
            reason = None if label == "ours" else skip_reason(repo, kernel)
            if reason:
                skipped.append(f"{dwarf} {kernel}  # {reason}")
            else:
                kept.append((dwarf, kernel, label))
    ordered = interleave(kept)
    if args.limit:
        ordered = ordered[: args.limit]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "kernels.txt"
    if path.exists() and not args.force:
        print(f"{path} exists; pass --force to rewrite it", file=sys.stderr)
        return 2
    lines = [f"{dwarf} {kernel} {label}" for dwarf, kernel, label in ordered]
    path.write_text("\n".join(lines) + "\n")
    (folder / "skipped.txt").write_text("\n".join(skipped) + "\n")
    ours = sum(1 for _, _, label in ordered if label == "ours")
    print(f"{len(ordered)} kernels ({ours} with our hand-guided file), {len(skipped)} skipped -> {path}")
    return 0


def read_kernels(folder: pathlib.Path) -> list[str]:
    path = folder / "kernels.txt"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `select` first")
    return [line.split()[1] for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def prompt_hash(known: Mapping[str, Any] | None = None) -> str:
    """The hash of the prompt's texts and, for an ablation (``known``: the campaign's settings), what it leaves out.
    Without an ablation it is the full pipeline's hash. Tools from before the ablation flags never reproduce an
    ablation's hash, so they refuse to run one instead of running the full pipeline under its name."""
    text = "".join(
        (api_smoke.SYSTEM, api_smoke.USER, api_loop.FORMAT, api_loop.FIRST, api_loop.LATER, api_loop.ANALYSIS)
        + tuple(pattern + text for pattern, text in api_loop.RULE_EDITS)
        + (
            api_loop.PROMPT_ORDER,
            api_loop.LATEST_DIFF,
            api_loop.LATEST_SAME,
            api_loop.OFFENDER,
            api_loop.KNOWLEDGE,
            api_loop.REPEATED,
            api_loop.SAME_CODE,
        )
        + tuple(h + t for h, t in api_loop.AUTHORING_EDITS)
        + (api_loop.TASK_PRECISION,)
    )
    if (known or {}).get("errors_only"):
        text += api_loop.ERRORS_ANALYSIS + api_loop.ERRORS_LATER
    text += "".join(f"\n{key}" for key in ("no_profile", "no_knowledge", "errors_only") if (known or {}).get(key))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def settings(args: argparse.Namespace, repo: pathlib.Path, known_base: str | None) -> dict[str, Any]:
    """This run's settings. A resumed campaign keeps its recorded base unless --base names another commit."""
    if args.base is None and known_base:
        return {**settings_rest(args), "base": known_base}
    base = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--verify", f"{args.base or 'origin/main'}^{{commit}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {**settings_rest(args), "base": base}


def settings_rest(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "provider": args.provider,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "iterations": args.iterations,
        "minutes": args.minutes,
        "steps": list(args.steps or default_steps(args.target)),
        "target": args.target,
        "report": args.report,
        "version": args.version,
        "independent": args.independent,
        "no_profile": args.no_profile,
        "no_knowledge": args.no_knowledge,
        "errors_only": args.errors_only,
    }


def default_steps(target: str) -> list[str]:
    return ["S", f"preset:{target}", f"ncu:{target}", f"ncu-full:{target}"]


@dataclasses.dataclass
class Board:
    """Thread-safe progress output: one line per event to the terminal and to campaign.log."""

    log: pathlib.Path
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def note(self, text: str) -> None:
        line = f"{datetime.datetime.now():%m-%d %H:%M:%S} {text}"
        with self.lock:
            print(line, flush=True)
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as f:
                f.write(line + "\n")


def export_base(repo: pathlib.Path, base: str, folder: pathlib.Path) -> pathlib.Path:
    """``folder/base-tree``: the base commit's files (``git archive``), read for every prompt. Made once per campaign,
    so the prompts never depend on the checkout or branch the campaign runs from."""
    tree = folder / "base-tree"
    stamp = tree / ".base"
    if stamp.is_file() and stamp.read_text().strip() == base:
        return tree
    partial = folder / "base-tree.partial"
    subprocess.run(["rm", "-rf", str(partial), str(tree)], check=True)
    partial.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(repo), "archive", base], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(partial)], input=archive, check=True)
    (partial / ".base").write_text(base + "\n")
    partial.rename(tree)
    return tree


def open_database(args: argparse.Namespace, note: Callable[[str], None] = print) -> campaign_db.Database | None:
    url = campaign_db.database_url()
    if not url:
        print(f"no database: put {campaign_db.URL_VAR}=<connection string> in keys.env (mode 600)", file=sys.stderr)
        return None
    return campaign_db.Database(url, texts=args.db_texts, note=note)


def adopt_campaign(db: campaign_db.Database, campaign: str, folder: pathlib.Path) -> None:
    """A campaign someone else started: write its kernels.txt and campaign.json from the database."""
    recorded, kernels = db.recorded(campaign)
    if recorded is None:
        return
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "kernels.txt").exists() and kernels:
        (folder / "kernels.txt").write_text("".join(f"{d or '-'} {k}\n" for d, k in kernels))
    if not (folder / "campaign.json").exists():
        api_loop.write_json(folder / "campaign.json", recorded)


def dwarfs_of(folder: pathlib.Path) -> dict[str, str]:
    lines = (folder / "kernels.txt").read_text().splitlines()
    return {line.split()[1]: line.split()[0] for line in lines if line.strip() and not line.startswith("#")}


#: The version tag a new campaign gets without --version: the pipeline as of 2026-12-06 (prompt, tools, settings).
VERSION = "v1"
#: Settings a flag left unset takes from the campaign's record, else from these.
DEFAULTS = {"max_tokens": 32000, "iterations": 5, "minutes": 10, "target": api_loop.TARGET, "report": api_loop.REPORT}
#: Flags that name a setting (argparse dest), in SETTINGS order without the base.
SETTING_FLAGS = (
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
    "version",
    "independent",
    "no_profile",
    "no_knowledge",
    "errors_only",
)


def fill_settings(args: argparse.Namespace, known: dict[str, Any] | None) -> None:
    """A flag left unset takes the campaign's recorded value (resuming or joining needs no flags), else DEFAULTS."""
    for key in SETTING_FLAGS:
        if getattr(args, key) is None and known and key in known:
            setattr(args, key, known[key])
    for key, value in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.version is None and not known:  # campaigns from before version tags keep none
        args.version = VERSION


def cmd_run(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    board = Board(folder / "campaign.log")
    db = open_database(args, board.note) if args.db else None
    if args.db:
        if db is None:
            return 2
        try:
            adopt_campaign(db, args.campaign, folder)
        except campaign_db.DatabaseError as e:
            print(f"database: {e}", file=sys.stderr)
            return 2
    kernels = read_kernels(folder)
    record = folder / "campaign.json"
    known = json.loads(record.read_text()) if record.exists() else None
    fill_settings(args, known)
    if not (args.model or os.environ.get("PIPELINE_AGENT_MODEL")):
        print("name a model: --model or PIPELINE_AGENT_MODEL (`llm_api.py models` lists them)", file=sys.stderr)
        return 2
    if sum(map(bool, (args.independent, args.no_profile, args.errors_only))) > 1:
        print(
            "--independent, --errors-only and --no-profile each set what later attempts see: name one", file=sys.stderr
        )
        return 2
    wanted = settings(args, repo, known["base"] if known else None)
    if known is not None:
        diff = {k: (known.get(k), wanted[k]) for k in SETTINGS if known.get(k) != wanted[k]}
        if diff and not args.force:
            for k, (old, new) in diff.items():
                print(f"campaign.json has {k}={old!r}, this run {new!r}", file=sys.stderr)
            print("a campaign keeps one setting: use a new --campaign, or --force", file=sys.stderr)
            return 2
        if args.force:
            known.update(wanted)
        wanted = known
    else:
        tools_sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True)
        wanted.update(
            campaign=args.campaign,
            created=api_loop.now(),
            prompt_hash=prompt_hash(wanted),
            tools_sha=tools_sha.stdout.strip(),
            seed_policy="sha256(kernel:iteration:retry) % 2**31",
        )
    if db is not None and wanted.get("prompt_hash") != prompt_hash(wanted):
        print(
            f"these tools build another prompt than campaign {args.campaign}'s (prompt hash {prompt_hash(wanted)}, the "
            f"campaign's {wanted.get('prompt_hash')}): run from its tools commit {wanted.get('tools_sha', '?')[:12]}",
            file=sys.stderr,
        )
        return 2
    api_loop.write_json(record, wanted)
    dwarfs = dwarfs_of(folder)
    if db is not None:
        try:
            db.join(wanted, [(dwarfs.get(k, ""), k) for k in kernels])
        except campaign_db.DatabaseError as e:
            print(f"database: {e}", file=sys.stderr)
            return 2
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True)
    cfg = api_loop.Config(
        campaign=args.campaign,
        repo=repo,
        base=wanted["base"],
        results=folder,
        tools=tools,
        model=wanted["model"],
        provider=wanted["provider"],
        temperature=wanted["temperature"],
        max_tokens=wanted["max_tokens"],
        reasoning_effort=wanted.get("reasoning_effort"),
        iterations=wanted["iterations"],
        minutes=wanted["minutes"],
        steps=tuple(wanted["steps"]),
        target=wanted.get("target", api_loop.TARGET),
        report=wanted.get("report", api_loop.REPORT),
        independent=bool(wanted.get("independent")),
        no_profile=bool(wanted.get("no_profile")),
        no_knowledge=bool(wanted.get("no_knowledge")),
        errors_only=bool(wanted.get("errors_only")),
        retry_wait_s=args.retry_wait,
        runner=campaign_db.runner_label(),
        tools_sha=head.stdout.strip(),
    )
    try:
        cfg.tree = export_base(repo, cfg.base, folder)
    except subprocess.CalledProcessError as e:
        print(f"could not export {cfg.base[:12]}: {e.stderr or e}", file=sys.stderr)
        return 2
    missing = None if args.no_preflight else preflight(tools)
    if missing:
        print(f"preflight: {missing}", file=sys.stderr)
        return 2
    pending = [k for k in kernels if not (folder / k / "summary.json").exists()]
    infra_in_a_row = [0]
    infra_lock = threading.Lock()
    stop_file = folder / "STOP"
    stop_file.unlink(missing_ok=True)
    finish_file = folder / "FINISH"  # finish the kernels in hand and this runner's unfinished ones, take no new one
    finish_file.unlink(missing_ok=True)
    finishing_noted = threading.Event()

    def finishing() -> bool:
        if not (args.finish or finish_file.exists()):
            return False
        if not finishing_noted.is_set():
            finishing_noted.set()
            board.note("finishing: no new kernels; the ones in hand and this runner's unfinished ones still run")
        return True

    stopping = threading.Event()

    def interrupted(*_: object) -> None:
        if stopping.is_set():
            raise KeyboardInterrupt
        stopping.set()
        board.note("stopping after the current iterations (Ctrl-C again to quit now)")

    previous = signal.signal(signal.SIGINT, interrupted)

    def stop() -> bool:
        return stopping.is_set() or stop_file.exists()

    work: queue.Queue[str] = queue.Queue()
    for k in pending:
        work.put(k)
    tried: set[str] = set()  # with the database: each kernel at most once per run, as from the local queue
    tried_lock = threading.Lock()
    where = "from the database's queue" if db is not None else "to run"
    board.note(f"campaign {args.campaign}: {len(pending)} of {len(kernels)} kernels {where}, {args.workers} workers")
    if db is not None:  # probe the queue before claiming anything
        try:
            counts = db.progress(args.campaign)
        except campaign_db.DatabaseError as e:
            print(f"database: {e}", file=sys.stderr)
            return 2
        board.note(
            f"queue of {args.campaign} ({wanted.get('version') or 'no version'}): "
            + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        )
    started = [0]  # kernels this run has taken, for --max-kernels

    def upload(kernel: str) -> None:
        if db is not None:
            db.upload_quietly(folder / kernel, wanted, dwarfs.get(kernel, ""))

    if db is not None:  # catch up on uploads an earlier run could not make
        for kernel in kernels:
            if any((folder / kernel).glob("iter*/result.json")):
                upload(kernel)

    def next_kernel() -> str | None:
        with tried_lock:
            if args.max_kernels is not None and started[0] >= args.max_kernels:
                return None
            started[0] += 1  # given back below when no kernel comes
        kernel = take_kernel()
        if kernel is None:
            with tried_lock:
                started[0] -= 1
        return kernel

    def take_kernel() -> str | None:
        if db is None:
            while True:
                try:
                    kernel = work.get_nowait()
                except queue.Empty:
                    return None
                if not finishing() or any((folder / kernel).glob("iter*/result.json")):
                    return kernel
        for wait in CLAIM_WAITS:  # never run a kernel without its claim: on errors wait, then give up
            try:
                with tried_lock:
                    done = {k for k in kernels if (folder / k / "summary.json").exists()}
                    kernel = db.claim(args.campaign, sorted(tried | done), own_only=finishing())
                    if kernel is not None:
                        tried.add(kernel)
                if kernel is not None:
                    board.note(f"{kernel}: marked running in the database")
                return kernel
            except campaign_db.DatabaseError as e:
                board.note(f"database: no claim ({e}); trying again in {wait:.0f} s")
                if stopping.wait(wait):
                    return None
        board.note("database: no claim after several tries; this worker stops (rerun `run --db` to resume)")
        return None

    def worker(k: int) -> None:
        slot = f"{args.campaign}-w{k}"
        while not stop():
            kernel = next_kernel()
            if kernel is None:
                return
            board.note(f"{kernel}: start in {slot}")
            try:
                summary = api_loop.run_kernel(
                    cfg, kernel, slot, stop=stop, note=board.note, saved=lambda kernel=kernel: upload(kernel)
                )
            except Exception as e:  # noqa: BLE001 - one kernel's bug must not end the campaign
                board.note(f"{kernel}: FAILED with {type(e).__name__}: {e}")
                api_loop.write_json(folder / kernel / "state.json", {"status": "crashed", "error": repr(e)})
                upload(kernel)
                continue
            upload(kernel)
            if summary is not None:
                board.note(
                    f"{kernel}: done {' '.join(summary['outcomes'])} best {summary['target']} {summary['best_ms']} ms"
                )
            status = folder / kernel / "state.json"
            infra = status.exists() and json.loads(status.read_text()).get("status") == "infra_error"
            with infra_lock:
                if infra:
                    infra_in_a_row[0] += 1
                elif summary is not None:
                    infra_in_a_row[0] = 0
                if infra_in_a_row[0] >= INFRA_PAUSE and not stopping.is_set():
                    stopping.set()
                    board.note(
                        f"pausing: {INFRA_PAUSE} kernels in a row stopped on infrastructure errors (see their "
                        "commands.log); fix the cause and rerun `run` to resume"
                    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in [pool.submit(worker, k) for k in range(1, args.workers + 1)]:
                future.result()
    finally:
        signal.signal(signal.SIGINT, previous)
    if db is not None:
        try:
            counts = db.progress(args.campaign)
        except campaign_db.DatabaseError as e:
            board.note(f"database: no progress ({e})")
            return 3
        board.note(
            f"campaign {args.campaign} in the database: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        )
        return 0 if set(counts) <= {"done"} else 3
    left = sum(1 for k in kernels if not (folder / k / "summary.json").exists())
    board.note(f"campaign {args.campaign}: {len(kernels) - left} of {len(kernels)} kernels finished")
    return 0 if left == 0 else 3


def cmd_db_sync(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    """Upload everything the campaign folder holds (idempotent): after an outage, or an older campaign."""
    del repo, tools
    db = open_database(args)
    record = folder / "campaign.json"
    if db is None or not record.exists():
        if db is not None:
            print(f"{record} is missing: nothing to upload", file=sys.stderr)
        return 2
    wanted = json.loads(record.read_text())
    wanted.setdefault("campaign", args.campaign)
    dwarfs = dwarfs_of(folder)
    kernels = read_kernels(folder)
    try:
        db.join(wanted, [(dwarfs.get(k, ""), k) for k in kernels])
        sent = 0
        for kernel in kernels:
            if any((folder / kernel).glob("iter*/result.json")):
                if db.upload(folder / kernel, wanted, dwarfs.get(kernel, ""), backfill=True):
                    sent += 1
                else:
                    print(f"{kernel}: skipped, the database has it running or finished by another runner")
        counts = db.progress(args.campaign)
    except campaign_db.DatabaseError as e:
        print(f"database: {e}", file=sys.stderr)
        return 1
    print(f"uploaded {sent} kernels of campaign {args.campaign} to schema {db.schema} as {db.runner}")
    print("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    return 0


def cmd_check(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    """Whether this machine can run the campaign: the database, the LLM platform and the cluster, each with the fix
    for what fails. It prints no secret and changes nothing."""
    del repo
    results: list[tuple[str, str | None, str]] = []  # (service, failure or None, what was found)
    record = folder / "campaign.json"
    settings = json.loads(record.read_text()) if record.exists() else {}

    url = campaign_db.database_url()
    if not url:
        results.append(("Neon", f"no {campaign_db.URL_VAR} in keys.env: ask the campaign's owner for it", ""))
    else:
        db = campaign_db.Database(url)
        try:
            recorded, kernels = db.recorded(args.campaign)
            counts = db.progress(args.campaign)
        except campaign_db.DatabaseError as e:
            results.append(("Neon", f"cannot connect ({e}): check the connection string and your network", ""))
        else:
            settings = recorded or settings
            found = (
                f"campaign {args.campaign}: {len(kernels)} kernels, "
                + (", ".join(f"{k} {v}" for k, v in sorted(counts.items())) or "none started")
                if recorded
                else f"connected; campaign {args.campaign} is not in the database yet (its first `run --db` adds it)"
            )
            results.append(("Neon", None, f"{found}; you run as {db.runner}"))

    model = args.model or settings.get("model") or os.environ.get("PIPELINE_AGENT_MODEL")
    try:
        llm = llm_api.connect(model=model or "-", provider=args.provider or settings.get("provider"), log=None)
        llm.retries = 1
        models = llm.models()
    except llm_api.LLMError as e:
        results.append(("LLM platform", f"{e}", ""))
    else:
        if model and model not in models:
            results.append(("LLM platform", f"the key works but cannot use {model} ({len(models)} models)", ""))
        else:
            results.append(
                ("LLM platform", None, f"{llm.provider.name} key works" + (f", {model} available" if model else ""))
            )

    try:
        env = api_loop.site_env(tools)
    except subprocess.CalledProcessError:
        results.append(("Cluster", "no site.env: copy site.env.example to site.env and set PIPELINE_ROOT", ""))
    else:
        host, account = env["PIPELINE_SSH"], env.get("PIPELINE_ACCOUNT", "dphpc")
        proc = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=20",
                host,
                "sacctmgr -n -P show assoc user=$USER format=account",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        accounts = set(proc.stdout.split())
        missing = None if proc.returncode == 255 else preflight(tools)
        if proc.returncode == 255:
            failure = f"ssh {host} failed ({(proc.stderr or proc.stdout).strip()[-160:]}): set up the ssh alias with key login"
        elif account not in accounts:
            failure = f"your cluster user has no Slurm account {account} (has: {' '.join(sorted(accounts)) or 'none'})"
        else:
            failure = missing
        results.append(("Cluster", failure, f"ssh {host} works, account {account}, tools current"))

    for service, failure, found in results:
        print(f"{'FAIL' if failure else 'OK  '} {service}: {failure or found}")
    return 1 if any(failure for _, failure, _ in results) else 0


def cmd_release(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    """Give your unfinished kernels back to the database's queue (they restart from iteration 1 elsewhere)."""
    del repo, tools, folder
    db = open_database(args)
    if db is None:
        return 2
    try:
        freed = db.release(args.campaign)
    except campaign_db.DatabaseError as e:
        print(f"database: {e}", file=sys.stderr)
        return 1
    print(f"released {len(freed)} kernels of {db.runner}: {' '.join(freed) or '-'}")
    return 0


def campaign_target(folder: pathlib.Path) -> str:
    record = folder / "campaign.json"
    return str(json.loads(record.read_text()).get("target", api_loop.TARGET)) if record.exists() else api_loop.TARGET


def kernel_status(folder: pathlib.Path, kernel: str) -> dict[str, Any]:
    d = folder / kernel
    if (d / "summary.json").exists():
        s = dict(json.loads((d / "summary.json").read_text()))
        s["status"] = "done"
        return s
    rows = iteration_records(folder, kernel)
    state = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {}
    ok = [r for r in rows if r["outcome"] == "ok"]
    target = campaign_target(folder)
    return {
        "kernel": kernel,
        "target": target,
        "status": state.get("status") or ("running" if rows else "pending"),
        "outcomes": [r["outcome"] for r in rows],
        "best_ms": min(r["medians"][target] for r in ok) if ok else None,
        "prompt_tokens": sum(c["prompt_tokens"] for r in rows for c in r["calls"]),
        "completion_tokens": sum(c["completion_tokens"] for r in rows for c in r["calls"]),
        "truncated_replies": sum(1 for r in rows for c in r["calls"] if c.get("finish_reason") == "length"),
    }


SHORT = {
    "ok": "ok",
    "validation_failed": "val",
    "error": "err",
    "timeout": "time",
    "module_state": "state",
    "no_code": "nocode",
    "static_failed": "static",
}


def cmd_status(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    del args, repo, tools
    counts: dict[str, int] = {}
    for kernel in read_kernels(folder):
        s = kernel_status(folder, kernel)
        counts[s["status"]] = counts.get(s["status"], 0) + 1
        if s["status"] == "pending":
            continue
        outcomes = " ".join(SHORT.get(o, o) for o in s["outcomes"])
        best = api_loop.fmt_ms(s.get("best_ms"))
        tokens = (s.get("prompt_tokens") or 0) + (s.get("completion_tokens") or 0)
        print(
            f"{kernel:36} {s['status']:12} {outcomes:34} best {s['target']} {best:>9} ms  {tokens / 1000:.0f}k tokens"
        )
    print("  ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    return 0


def report_ms(measure: dict[str, Any] | None) -> float | None:
    if not measure or measure.get("outcome") != "ok" or measure.get("ms") is None:
        return None
    return float(measure["ms"])


def iteration_row(kernel: str, target: str, r: dict[str, Any]) -> dict[str, Any]:
    calls, tm, ncu = r.get("calls") or [], r.get("timings") or {}, r.get("ncu") or {}
    top = max(ncu.get("launches") or [{}], key=lambda launch: launch.get("time_ms") or 0)
    return {
        "kernel": kernel,
        "iteration": r["iteration"],
        "outcome": r["outcome"],
        "sha": r.get("sha"),
        "S_ms": r["medians"].get("S"),
        "target": target,
        "target_ms": r["medians"].get(target),
        "bound": r.get("bound"),
        "roof_pct": r.get("roof_pct"),
        "calls": len(calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "reasoning_tokens": sum(c.get("reasoning_tokens") or 0 for c in calls),
        "cached_tokens": sum(c.get("cached_tokens") or 0 for c in calls),
        "truncated": sum(1 for c in calls if c.get("finish_reason") == "length"),
        **{f"{phase}_s": tm.get(phase) for phase in api_loop.PHASES},
        "gpu_seconds": r.get("gpu_seconds"),
        "wall_seconds": r.get("wall_seconds"),
        "steps_s": " ".join(f"{k}={v}" for k, v in (r.get("step_seconds") or {}).items()),
        "ncu_kernel_ms": ncu.get("kernel_time_ms"),
        "ncu_launches": ncu.get("launch_count"),
        "dram_read_MB": ncu.get("dram_read_MB"),
        "dram_write_MB": ncu.get("dram_write_MB"),
        "l2_MB": ncu.get("l2_MB"),
        "gflop": round(sum((ncu.get("flops") or {}).values()) / 1e9, 3) if ncu.get("flops") else None,
        "top_launch": top.get("name"),
        "top_dram_pct": top.get("dram_pct"),
        "top_sm_pct": top.get("sm_pct"),
        "top_regs": top.get("regs"),
        "hypothesis": (r.get("hypothesis") or "")[:300],
    }


def iteration_records(folder: pathlib.Path, kernel: str) -> list[dict[str, Any]]:
    paths = sorted((folder / kernel).glob("iter*/result.json"), key=lambda p: int(p.parent.name.removeprefix("iter")))
    return [json.loads(p.read_text()) for p in paths]


def write_iterations(folder: pathlib.Path, dwarfs: dict[str, str]) -> pathlib.Path:
    """iterations.csv, and each kernel's log.md written again from its saved result.json files."""
    settings = json.loads((folder / "campaign.json").read_text()) if (folder / "campaign.json").exists() else {}
    target = settings.get("target", api_loop.TARGET)
    path = folder / "iterations.csv"
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=ITERATION_COLUMNS, extrasaction="ignore")
        out.writeheader()
        for kernel in read_kernels(folder):
            records = iteration_records(folder, kernel)
            for r in records:
                out.writerow(iteration_row(kernel, target, r))
            if records:
                summary_path = folder / kernel / "summary.json"
                summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
                api_loop.write_log(folder / kernel, kernel, dwarfs.get(kernel, ""), settings, records, summary)
    return path


def cmd_summarize(args: argparse.Namespace, repo: pathlib.Path, tools: pathlib.Path, folder: pathlib.Path) -> int:
    del args, repo, tools
    dwarfs = dwarfs_of(folder)
    path = folder / "summary.csv"
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        out.writeheader()
        for kernel in read_kernels(folder):
            s = kernel_status(folder, kernel)
            first, best = s.get("iter1_ms"), s.get("best_ms")
            ours, theirs = report_ms(s.get("reference")), report_ms(s.get("report"))
            # Only measurements at the same size are compared (a campaign could change --report on resume with --force).
            same = (s.get("report") or {}).get("size") == (s.get("reference") or {}).get("size")
            out.writerow(
                {
                    **s,
                    "dwarf": s.get("dwarf") or dwarfs.get(kernel, ""),
                    "outcomes": " ".join(s.get("outcomes", [])),
                    "speedup_best_vs_iter1": f"{first / best:.3f}" if first and best else "",
                    "report_size": (s.get("report") or {}).get("size", ""),
                    "report_ms": theirs,
                    "reference_report_size": (s.get("reference") or {}).get("size", ""),
                    "reference_report_ms": ours,
                    "speedup_report_vs_reference": f"{ours / theirs:.3f}" if ours and theirs and same else "",
                }
            )
    print(f"wrote {path}")
    print(f"wrote {write_iterations(folder, dwarfs)} and each kernel's log.md")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["select", "run", "status", "summarize", "db-sync", "release", "check"])
    p.add_argument("--campaign", required=True, help="campaign name (folder, cluster slots, ref prefix)")
    p.add_argument("--results", help="parent of the campaign folder (default $PIPELINE_RESULTS/api-campaign)")
    p.add_argument("--model", help="model id (default PIPELINE_AGENT_MODEL)")
    p.add_argument("--provider", help="provider from providers.toml (default PIPELINE_AGENT_PROVIDER or its default)")
    p.add_argument("--temperature", type=float)
    p.add_argument(
        "--max-tokens", type=int, help="reply budget, thinking included (default: the campaign's, else 32000)"
    )
    p.add_argument(
        "--reasoning-effort",
        help="for reasoning models, whose thinking counts in --max-tokens; values depend on the model (GLM-5.3: "
        "low/medium/high; DeepSeek V4.1: low/high/xhigh/max); unset leaves the model's default",
    )
    p.add_argument("--iterations", type=int, help="attempts per kernel (default: the campaign's, else 5)")
    p.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        choices=range(1, MAX_WORKERS + 1),
        metavar=f"1..{MAX_WORKERS}",
        help=f"kernels at a time; each uses at most one GPU job, and the cluster takes {MAX_WORKERS} submitted jobs",
    )
    p.add_argument("--minutes", type=int, help="gpu.sh -t per iteration (default: the campaign's, else 10)")
    p.add_argument("--target", help="preset each iteration is timed and profiled at (default: the campaign's, else L)")
    p.add_argument(
        "--report",
        help="preset of the report measurement, docs/sample_sc_triton.md's (default: the campaign's, else L)",
    )
    p.add_argument(
        "--version",
        help="the campaign's version tag, recorded in campaign.json and every database row (default: the "
        f"campaign's, else {VERSION})",
    )
    p.add_argument(
        "--independent",
        action="store_const",
        const=True,  # unset stays None: the campaign's recorded value, and campaigns from before the flag still resume
        help="every attempt gets attempt 1's prompt and no feedback, so a kernel's result is the best of --iterations "
        "independent samples (default: the campaign's, else attempts see the earlier ones)",
    )
    p.add_argument(
        "--no-profile",
        action="store_const",
        const=True,
        help="ablation: later attempts see the earlier code, errors and times, but no roofline and no Nsight Compute "
        "digest, which are still recorded (default: the campaign's, else both are shown)",
    )
    p.add_argument(
        "--errors-only",
        action="store_const",
        const=True,
        help="ablation: later attempts see the latest validated code, the errors and the outcomes, but no time, no "
        "profile and not which attempt was the fastest; all are still recorded (default: the campaign's, else off)",
    )
    p.add_argument(
        "--no-knowledge",
        action="store_const",
        const=True,
        help="ablation: leave the knowledge base out of the system message (default: the campaign's, else it is in)",
    )
    p.add_argument(
        "--max-kernels",
        type=int,
        help="run: take at most this many kernels, then stop (default: until the queue is empty)",
    )
    p.add_argument(
        "--finish",
        action="store_true",
        help="run: take no new kernels, only finish this runner's unfinished ones (as `touch FINISH` does in a "
        "running campaign)",
    )
    p.add_argument(
        "--steps", nargs="+", help="gpu.sh steps per iteration (default S preset:T ncu:T ncu-full:T, T=--target)"
    )
    p.add_argument("--base", help="commit every attempt is made on (default origin/main; kept on resume)")
    p.add_argument("--limit", type=int, help="select: keep only the first N kernels (a pilot)")
    p.add_argument("--force", action="store_true", help="select: rewrite kernels.txt; run: accept new settings")
    p.add_argument("--retry-wait", type=float, default=60.0, help=argparse.SUPPRESS)
    p.add_argument("--no-preflight", action="store_true", help="run: skip the check of the cluster's tools")
    p.add_argument(
        "--db", action="store_true", help=f"run: share the campaign through the database ({campaign_db.URL_VAR})"
    )
    p.add_argument(
        "--db-texts",
        action="store_true",
        help="with the database: store prompt texts and reasoning too (prompts quote the NumPy references); "
        "default the replies and the prompts' hashes",
    )
    # Tests only: another main checkout, a folder with stand-ins for the pipeline scripts.
    p.add_argument("--repo", help=argparse.SUPPRESS)
    p.add_argument("--tools", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    repo = pathlib.Path(args.repo).resolve() if args.repo else repo_root()
    tools = pathlib.Path(args.tools).resolve() if args.tools else HERE
    try:
        folder = campaign_dir(args, tools)
    except subprocess.CalledProcessError:
        if args.command != "check":
            raise
        folder = pathlib.Path("no-site-env") / str(args.campaign)  # check reports the missing site.env
    commands = {
        "select": cmd_select,
        "run": cmd_run,
        "status": cmd_status,
        "summarize": cmd_summarize,
        "db-sync": cmd_db_sync,
        "release": cmd_release,
        "check": cmd_check,
    }
    return commands[args.command](args, repo, tools, folder)


if __name__ == "__main__":
    sys.exit(main())
