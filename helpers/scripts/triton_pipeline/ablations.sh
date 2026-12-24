#!/bin/bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The five ablation campaigns of docs/triton_pipeline/decisions/2026-12-24-ablations.md, side by side in tmux, one
# worker each. Run it on the cluster's login node, from a clean checkout.
#
#   ablations.sh prepare   write each campaign's kernels.txt (never overwrites) and print the commands
#   ablations.sh start     prepare, then start every campaign that is not running; also resumes them
#   ablations.sh status    progress of each campaign
#   ablations.sh stop      stop each campaign after its current attempt
set -eu
here=$(cd "$(dirname "$0")" && pwd -P)
# shellcheck source=site.sh
source "$here/site.sh"
export PATH=$PIPELINE_ROOT/bin:$PATH
root=$PIPELINE_RESULTS/api-campaign
settings=(--base 73588b599e7964347505e3623b71eacdd9f289d2 --version ab --iterations 10 --workers 1
  --model CSCS-Inference/deepseek-ai/DeepSeek-V4.1-Flash-1017-batch --temperature 0.7
  --max-tokens 128000 --reasoning-effort low --minutes 10 --target L --report L)
campaigns=(ds-low-ab-full ds-low-ab-independent ds-low-ab-errors ds-low-ab-times ds-low-ab-noknowledge)
flag() {
  case $1 in
    *-independent) echo --independent ;;
    *-errors) echo --errors-only ;;
    *-times) echo --no-profile ;;
    *-noknowledge) echo --no-knowledge ;;
  esac
}
campaign_py() { uv run --no-project --python 3.12 "$here/api_campaign.py" "$@"; }

prepare() {
  for c in "${campaigns[@]}"; do
    mkdir -p "$root/$c"
    [ -f "$root/$c/kernels.txt" ] || cat > "$root/$c/kernels.txt" <<'K'
dense_linear_algebra doitgen
dynamic_programming nussinov
finite_state_machine dfa
map_reduce arc_distance
n_body_methods force_lj
sparse_linear_algebra cp2k_density_matrix_trs4
spectral_methods chebyshev_filter_subspace
structured_grids cloudsc_snow_autoconversion
unstructured_grids icon_gather
dense_linear_algebra scattering_self_energies
map_reduce mandelbrot_escape_count
structured_grids vector_stencil_4d
dense_linear_algebra trisolv
structured_grids stencil_4d_vc
dense_linear_algebra ludcmp
structured_grids conv_3d
dense_linear_algebra bicg
structured_grids vadv
structured_grids icon_w_solve
structured_grids cloudsc_sedimentation
K
    # shellcheck disable=SC2046
    echo "$c: $(wc -l < "$root/$c/kernels.txt") kernels:" run --db --campaign "$c" $(flag "$c") "${settings[@]}"
  done
}

case ${1:-} in
  prepare) prepare ;;
  start)
    if [ -n "$(git -C "$here" status --porcelain --untracked-files=no)" ]; then
      echo "ablations.sh: this checkout has uncommitted changes; the campaigns record its commit" >&2
      exit 2
    fi
    prepare
    for c in "${campaigns[@]}"; do
      if tmux has-session -t "=$c" 2>/dev/null; then echo "$c: already running"; continue; fi
      tmux new-session -d -s "$c" "bash '$here/ablations.sh' one $c"
      echo "$c: started (tmux attach -t $c)"
      sleep 20  # one after the other: each makes its base tree and database rows first
    done ;;
  one)
    # shellcheck disable=SC2046
    campaign_py run --db --campaign "$2" $(flag "$2") "${settings[@]}" 2>&1 | tee -a "$root/$2/run.log" ;;
  status) for c in "${campaigns[@]}"; do
      tmux has-session -t "=$c" 2>/dev/null && echo "== $c: running" || echo "== $c: not running"
      tail -n 3 "$root/$c/campaign.log" 2>/dev/null || true
    done ;;
  stop) for c in "${campaigns[@]}"; do [ -d "$root/$c" ] && touch "$root/$c/STOP"; done ;;
  *) sed -n '5,12p' "$0"; exit 2 ;;
esac
