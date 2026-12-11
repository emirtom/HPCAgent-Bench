# Each cluster checkout cost 71,000 files of the 512,000-file scratch quota, because uv copied every package into its venv

Status: resolved on 2026-12-06 (branch `justus/api-automization`, not yet on `main`, `sync.sh`)

- **What happens:** the student cluster's `/scratch/users/<user>` allows 100 GiB and 512,000 files. `sync.sh` ran
  `uv sync` without a link mode and uv copied the packages (torch, nvidia, triton, jax...) from its cache into each
  checkout's `.venv`: about 7 GB and 65,000 files per checkout, on top of the cache's own 64,000. Each sync also sent
  the whole history as a 70 MB bundle and left it in `batches/bundles/`.
- **Evidence:** 2026-12-06, emirtom's scratch at 37 GiB and 367,255 files with four checkouts; the same torch library
  had link count 1 in two checkouts. Scratch is NFS and hardlinks work there.
- **What we do:** `sync.sh` sets `UV_LINK_MODE=hardlink` (a checkout now costs about 12,500 files), sends only the
  commits the checkout lacks (about 1 s instead of 26 to 114 s per sync), and deletes the bundle once fetched.
  An existing checkout is relinked by deleting its `.venv` and syncing again. After that, emirtom's scratch was at
  8.7 GB and about 110,000 files (unique inodes; `find | wc -l` counts each hardlink).
- **Open:** remove a campaign's worker checkouts (`batches/<campaign>-w<k>`) when the campaign is done.
