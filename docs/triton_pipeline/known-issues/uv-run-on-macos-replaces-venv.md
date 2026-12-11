# `uv run` inside the repository on macOS replaces the local .venv with an empty one

Status: worked around

- **What happens:** `uv.lock` resolves for Linux only, so `uv run` (without `--no-project`) in the repository on a
  Mac cannot install the project, removes the existing `.venv` and leaves an empty one in its place.
- **Evidence:** 2026-12-06, `uv run --python 3.12 python <script>` in the repository on emirtom's Mac deleted a
  working `.venv`.
- **What we do:** on a Mac, run the pipeline tools with `uv run --no-project --python 3.12 ...` (as the tools README
  does) and the Python-heavy work (pre-commit, the bench itself) in a cluster checkout's venv.
- **Open:** whether the lockfile should also resolve for macOS.
