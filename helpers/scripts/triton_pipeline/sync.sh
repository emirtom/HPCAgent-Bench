#!/bin/bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Put a local commit into a per-batch cluster checkout (run LOCALLY, from any directory).
#
#   sync.sh <local-repo-or-worktree> <batch-name> [<sha>]      (sha defaults to HEAD)
#
# Creates $PIPELINE_BATCHES/<batch-name> (site.sh) on first use, then fetches the bundle,
# checks out the SHA detached and runs uv sync --extra nvgpu, leaving a clean tree. Never pushes anywhere else.
# Scratch has a file quota (512,000 on the student cluster): the bundle holds only the commits the checkout lacks
# (the full history, about 70 MB, on first use), is deleted once fetched, and the venv hardlinks uv's cache, so a
# checkout costs about 13,000 files instead of 71,000.
# Prints "SYNCED <checkout> <sha>" on success.
set -euo pipefail

# A core dump lands in the crashing process's CWD (the checkout) and Slurm propagates the
# SUBMITTER's core limit, so the floor has to be set here.
ulimit -c 0
REPO=$1 BATCH=$2
SHA=$(git -C "$REPO" rev-parse "${3:-HEAD}")
# shellcheck source=site.sh
source "$(dirname "$0")/site.sh"
REMOTE_DIR=$PIPELINE_BATCHES/$BATCH
BUNDLE_LOCAL=$(mktemp -d)/$BATCH.bundle
# A bundle needs a ref: a private one per batch (refs/pipeline/<batch>), never a branch.
git -C "$REPO" update-ref "refs/pipeline/$BATCH" "$SHA"
# What the checkout has already: its HEAD, when this repository knows that commit.
THERE=$(ssh "$PIPELINE_SSH" "mkdir -p $PIPELINE_BATCHES/bundles && git -C $REMOTE_DIR rev-parse -q --verify HEAD 2>/dev/null || true")
if [ -n "$THERE" ] && git -C "$REPO" merge-base --is-ancestor "$SHA" "$THERE" 2>/dev/null; then
  : # the checkout has the commit: nothing to send
elif [ -n "$THERE" ] && git -C "$REPO" cat-file -e "$THERE^{commit}" 2>/dev/null; then
  git -C "$REPO" bundle create -q "$BUNDLE_LOCAL" "refs/pipeline/$BATCH" "^$THERE"
else
  git -C "$REPO" bundle create -q "$BUNDLE_LOCAL" "refs/pipeline/$BATCH"
fi
if [ -f "$BUNDLE_LOCAL" ]; then
  scp -q "$BUNDLE_LOCAL" "$PIPELINE_SSH:$PIPELINE_BATCHES/bundles/$BATCH.bundle"
fi
rm -rf "$(dirname "$BUNDLE_LOCAL")"
ssh "$PIPELINE_SSH" bash -s -- "$REMOTE_DIR" "$SHA" "$BATCH" "$PIPELINE_ROOT" <<'EOF'
set -euo pipefail
dir=$1 sha=$2 batch=$3 root=$4
bundle=$root/batches/bundles/$batch.bundle
# Hardlinks from the cache share its files' inodes (uv copied by default here: 71,000 files per checkout).
export PATH=$root/bin:$PATH UV_CACHE_DIR=$root/.cache/uv UV_LINK_MODE=hardlink
if [ ! -d "$dir/.git" ]; then
  git init -q "$dir"
fi
if [ -f "$bundle" ]; then
  git -C "$dir" fetch -q "$bundle" "+refs/pipeline/$batch:refs/pipeline/$batch"
  rm -f "$bundle"
fi
git -C "$dir" checkout -q --detach "$sha"
# Every time, not only on a fresh clone: a checkout moved to another release (1.0.0 to 1.0.5) must not keep the old
# packages. uv sync is a no-op when the environment already matches uv.lock.
(cd "$dir" && uv sync -q --extra nvgpu)
test -z "$(git -C "$dir" status --porcelain)" || { echo "checkout $dir is not clean"; exit 4; }
echo "SYNCED $dir $(git -C "$dir" rev-parse HEAD)"
EOF
