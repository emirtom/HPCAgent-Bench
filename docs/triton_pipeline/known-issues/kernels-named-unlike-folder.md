# Kernels whose manifest is named unlike their folder were left out of the pool and the API campaign

Status: resolved on `emre/improve-pipeline` (2026-12-18)

- **What happens:** `todo.sh` listed a kernel only if its manifest `<kernel>.yaml` had the folder's name, and
  `api_smoke.kernel_dir` and `gpu_run.sh` looked the folder up by the kernel's name. Seven of the 179 scientific
  kernels break that: `warpx_boris_push`, `warpx_esirkepov_deposition` and `warpx_field_gather` (folders
  `boris_push/`, `esirkepov_deposition/`, `field_gather/`), and four variants that share a folder and module with a
  base kernel: `gemm_long_k` and `gemm_tall_skinny` (`gemm/`), `bicg_solvers` (`bicg/`) and
  `icon_velocity_tendencies_multiblock` (`icon_velocity_tendencies/`). None of them was in the pool, so
  `ds-low-full` and `ds-low-v4` ran 150 and 145 kernels without them, and nothing said so.
- **Evidence:** 179 manifests under `scientific_computing/*/*/`; `todo.sh --all` plus `--done` listed 172. Of the 29
  scientific kernels not in `ds-low-full`, 4 are left out only by this (the three WarpX kernels and the ICON
  multiblock variant); the other three would have been skipped anyway (`gemm_*` for BLAS, `bicg_solvers` for sparse
  inputs).
- **What we do:** the kernel name comes from the manifest and the folder from where the manifest is, in `todo.sh`,
  `api_smoke.kernel_dir` and `gpu_run.sh`; `tests/test_api_campaign.py` checks that the pool lists every manifest.
  A variant shares its folder's Triton file (the manifest's `module_name`), so one `velocity_tendencies_triton.py`
  has to pass both ICON manifests, and the folder-level "done" check stays right.
- **Open:** a campaign generates a variant on its own (its own attempts, its own best file), so for the variants the
  campaign's best files can disagree with the one file the repository can hold.
