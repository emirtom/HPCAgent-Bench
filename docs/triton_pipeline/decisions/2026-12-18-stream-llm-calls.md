# Campaign LLM calls are streamed, mid-campaign in ds-low-v4

Date: 2026-12-18

`api_loop.py` passes a `stream=` callback to `llm_api.complete`, so every campaign call is a streamed request; the
streamed pieces are folded into the same `Reply` (text, reasoning, tokens, finish reason, served model) as before, and
nothing else changes: prompt hash `3d06b7401e3b`, settings and the sampling values logged per call are the same.
Changed while `ds-low-v4` runs, against the rule that tools stay fixed during a campaign. Who: Emre. Why: on
2026-12-18 the Swiss AI platform started answering a non-streamed request whose reply takes over 301 s with `504: The
model did not reply within 301 s ... For a long reply, stream the request`; `amg_setup` hit it twice, about 27
minutes per try. In `ds-low-full` and the first 145 kernels of `ds-low-v4` the calls took 390 to 410 s in the median
and up to 4,560 s, so most calls would now fail and end their kernels as infrastructure errors. Streaming changes the
transport only, not what the model is asked or how its answer is used, so the 29 kernels added on 2026-12-18 stay
comparable with the first 145. A streamed call fails after 120 s without a piece (`llm_api.idle_s`) and is retried as
before. Everyone running `ds-low-v4` pulls this commit before joining or resuming.
