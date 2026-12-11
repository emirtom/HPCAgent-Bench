# HPCAgent-Bench: Triton kernel pipeline fork

Repository conventions (layout, setup, tests, style, commits) are in `CONTRIBUTING.md`.

Work on the Triton kernel pipeline starts in `docs/triton_pipeline/`: `README.md` (team workflow and branches),
`STATUS.md` (next steps, open questions), `claims/` (who works on which kernels), `decisions/` (one file per
decision, with its reason) and `known-issues/` (one file per problem). Read them before pipeline or kernel work, and
record a decision, a newly found issue or a change of plan in the same commit as the change: they are the team's shared memory, since Claude's own memory stays on one machine.

"Continue implementation" means the `/triton-batch` skill (`.claude/skills/triton-batch/SKILL.md`). Running or
joining the API campaign (branch `emre/improve-pipeline` from v3 on, `justus/api-automization` before) means the `/api-campaign` skill, which follows
`docs/triton_pipeline/api-campaign.md`. Tools and the
per-person cluster settings (`site.env`) are described in `helpers/scripts/triton_pipeline/README.md`.
