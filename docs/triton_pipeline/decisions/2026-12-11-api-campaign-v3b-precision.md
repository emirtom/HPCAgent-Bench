# Campaign v3b names each kernel's precision and drops the authoring guide's float64 advice; v3 is abandoned

Date: 2026-12-11

Amends 2026-12-11-api-campaign-v3.md: the campaign runs as `ds-low-v3b` (version `v3b`), on the same 24 kernels and
settings; `ds-low-v3` was stopped after its first iteration and released, and is not a result. On top of v3's
changes, the campaign prompt replaces the "Precision" and "Check and time it" sections of the quoted
`docs/triton_authoring.md` (which tell a scientific baseline to validate at float64) with the campaign's rule, and the
task names the precision the kernel runs at, resolved as `hpcagent_bench.spec.kernel_datatype` resolves
`fp32-if-allowed` (a test checks every manifest against it). The module must still work at both precisions. Side A
uses v3b's attempt-1 prompt. Who: Emre; the supervisor confirmed `fp32-if-allowed` is right for the Triton-vs-CPU
sample (each kernel is checked at the precision it runs). Why: in `ds-low-full`, 126 manifests have no
`allowed_precisions` and ran at float32, while the prompt's only explicit statement said float64; the model's first
attempt mentioned fp64 for 72 of them and designed around fp64 speed for at least 20.
