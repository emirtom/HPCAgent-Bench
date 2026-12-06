# LLM calls through an API go through one provider layer, llm_api.py

Date: 2026-12-05

`helpers/scripts/triton_pipeline/llm_api.py` sends a pipeline's messages to an LLM through any OpenAI-compatible API
(`providers.toml`: the Swiss AI research platform `api.swissai.svc.cscs.ch` by default, OpenAI, Anthropic, or any base
URL) and returns the reply. The model is chosen per run, and every call can be logged with its provider, model,
sampling, messages, reply, tokens and time. It holds no prompt text and no pipeline logic: building prompts, checking
and measuring kernels and keeping versions stay in the pipeline, which is still being improved
(2026-12-04-improve-pipeline-before-automation.md). Who: Justus. Why: the API automation of the pipeline and the
best-of-10 experiment both need model calls whose provider and model can be swapped and whose conditions are
recorded (2026-12-03-experiment-best-of-10-vs-pipeline.md); this part does not depend on how the pipeline ends up.
On 2026-12-04, GLM-5.3, Kimi-K3.1-Pro, Qwen3.8-27B and DeepSeek-V4.1-Flash on the Swiss platform passed a tool-call
check; gpt-oss-120b did not use the tool result.
