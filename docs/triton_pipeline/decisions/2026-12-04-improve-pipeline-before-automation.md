# Improve and finalize the pipeline before automating it

Date: 2026-12-04

Changes the order of the "Pipeline and automation" workstream of 2026-12-03-experiment-best-of-10-vs-pipeline.md;
the rest of that decision and 2026-12-03-hypothesis-chain.md stand.

The pipeline itself is improved first, on branch `emre/improve-pipeline`: ideas from papers on LLM kernel generation
and optimization, a refined agent loop, possibly more agents (for example an orchestrator). Once it is final it is run
with Claude Code on our kernels; automation through LLM APIs and a general API come after that, on
`emre/pipeline-automation`. Who: Emre. Why: automating a pipeline that is still changing would have to be redone;
a fixed pipeline also gives the analysis and experiment workstreams stable results to analyze and benchmark.
