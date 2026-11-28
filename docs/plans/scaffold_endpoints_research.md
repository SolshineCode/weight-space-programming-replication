# Scaffold / endpoint research (2026-11-24, web only, no paid calls)
V = read on an official page (via fetch summary); U = unverified (third-party, conflicting, or not found).
Caveat: pages were read through a summarising fetcher, not raw; re-check key figures before spending.

## 1. Kimi K3.1 Pro
- Scaffolds in Moonshot's own benchmarks. V (HF card footnotes, https://huggingface.co/moonshotai/Kimi-K3.1-Pro):
  Claude Code for Terminal-Bench 4.0, SWE-Marathon v1.1, DeepSWE v1.1, ProgramBench;
  Kimi Code for BioMysteryBench, ExploitGym, xdev-bench-hard, Agents' Last Exam; Kimi Agent harness for OSWorld V2.1.
  Blog (https://kimi.com/blog/kimi-k3-1-pro) also names OpenHands (HANDBOOK.md). V. mini-swe-agent: not mentioned. V.
  => Claude Code is the primary SWE-style scaffold Moonshot reports with.
- Anthropic-compatible endpoint. V (https://platform.kimi.ai/docs/guide/claude-code-kimi.md):
  ANTHROPIC_BASE_URL=https://api.moonshot.ai/anthropic, key in ANTHROPIC_AUTH_TOKEN, platform key must match platform.
  Docs inconsistent on model id: example uses `kimi-k3[1m]`, curl check uses `kimi-k3.1-pro`. Set OPUS/SONNET/HAIKU/FABLE
  and CLAUDE_CODE_SUBAGENT_MODEL, else unconfigured tiers fail silently. Example sets CLAUDE_CODE_AUTO_COMPACT_WINDOW=1000000.
  Separate Kimi Code subscription endpoint https://api.kimi.ai/coding/ with model `k3.1-pro` (search snippet, U).
- Preserved thinking. V (HF card): pass the complete assistant message back as-is incl. reasoning_content and tool_calls.
  reasoning_effort low|high|max, default max. Platform guide: K3 always reasons, Preserved Thinking enabled.
- Sampling. V (HF card + blog): all results at reasoning effort max, temperature 1.0, top_p 0.95 (BrowseComp top_p 1.0).
  Stated as the eval setting, not labelled a "recommendation".
- Max output tokens: not found in any official page read. U. Context 1,048,576 tokens. V (platform pricing page).
- Native precision. V (HF card): MXFP4 weights, MXFP8 activations, QAT. (File tensor types F32/BF16/U8.)
- PAYG price. U (third-party https://aicybr.com/blog/kimi-k3-1-pro-api-open-weights-benchmarks-cyber-training, 25 Oct):
  $2.00/M input, $10.00/M output, cache hit $0.20, cache write $2.00; highspeed variant $4/$20. Batch = 60% of standard (V, platform).
  Official pricing table did not render; confirm at platform.kimi.ai/docs/pricing.
- OpenRouter lists moonshotai/kimi-k3.1-pro with 22 providers, input $0.24-$4.60, output $6.20-$23 (V, openrouter page).

## 2. GLM-5.3 (Z.ai)
- Endpoint https://api.z.ai/api/anthropic listed as the Anthropic Message Protocol URL. V (https://docs.z.ai/guides/llm/glm-5.3.md).
- PAYG vs Coding Plan: NOT resolved. The official page documents the Anthropic URL only in a Coding Plan context, and says
  former/expired Coding Plan subscribers can currently use the model API only via the OpenAI-compatible protocol. V.
  Third-party: Coding Plan quota cannot be used for direct API calls/CI (Novita, U); per-token API $1.40 in / $4.40 out (VentureBeat, U).
  Whether a plain PAYG key is accepted on /api/anthropic: UNVERIFIED. Needs one tiny test call (cents) to settle.
- Thinking: GLM-5.3 thinking forced on; reasoning_effort low|high|max, default max. V.
  Preserved thinking (clear_thinking:false): docs say for models before GLM-5.4 it is on by default only on the Coding Plan
  endpoint and off on the standard API; reasoning_content must be returned complete and unmodified. V
  (https://docs.z.ai/guides/capabilities/thinking-mode). Whether the Anthropic endpoint preserves thinking blocks: not stated. U.
- Coding Plan prices: "from $18/month" V (https://docs.z.ai/devpack/overview). Lite $18, Pro $80, Max $168 per month: U (Novita
  https://blogs.novita.ai/z-ai-coding-plan-pricing/). Quotas V: Lite 2,000 credits/5h + 10,000/wk; Pro 12,000/5h + 60,000/wk;
  Max 28,000/5h + 140,000/wk. Off-peak (all weekend) calls use 50% credits. V.

## 3. OpenRouter
- Anthropic-compatible endpoint for Claude Code: ANTHROPIC_BASE_URL=https://openrouter.ai/api, ANTHROPIC_AUTH_TOKEN=<OR key>,
  ANTHROPIC_API_KEY="" . V (https://openrouter.ai/docs/guides/guides/claude-code-integration).
  Model roles overridden via ANTHROPIC_DEFAULT_{FABLE,OPUS,SONNET,HAIKU}_MODEL and CLAUDE_CODE_SUBAGENT_MODEL; models must be chat-capable.
  Official warning: "only guaranteed to work with the Anthropic first-party provider"; may not work correctly with others. V.
  Whether z-ai/glm-5.3 and moonshotai/kimi-k3.1-pro work through it: not stated; needs a test. U.
- Reasoning passback: guide says the Anthropic-compatible interface passes through "Thinking" blocks and native tool use (V, generic claim).
  The reasoning-tokens doc (https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) documents replay of reasoning /
  reasoning_content / reasoning_details on Chat Completions, in original order, unedited; it does NOT say the Messages endpoint
  preserves reasoning_details for non-Anthropic models. V that it is undocumented; behaviour U.
- Provider pinning: the guide's only example is `provider: {only:["anthropic/fast"]}`, via provider.order / provider.only in the
  request body (V). Claude Code cannot add body fields natively; pinning via this endpoint is not documented. Alternatives:
  per-account provider preferences / model-slug variants (U, not read).

## Implication for WSP scaffold choice (opinion)
- Kimi direct (api.moonshot.ai/anthropic) is the best-documented Claude Code path, and matches Moonshot's own eval scaffold.
- Z.ai needs a 1-call test to know if PAYG works on the Anthropic URL; otherwise Coding Plan ($18+) is the documented route.
- OpenRouter via Claude Code is officially best-effort for non-Anthropic models and reasoning passback is unproven; smoke-test
  multi-turn tool calls (check reasoning is returned) before any batch.
