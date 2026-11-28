# Pre-registration: replicate Takehi et al. Experiment 1 with GLM-5.3 as the only changed component
Written 2026-11-08 BEFORE the GLM runs reported below, committed before results are interpreted. Deviations are logged, never silently fixed.

Question (theirs, unchanged): can a model tell which game a policy network was trained on, from its weights alone, with an open answer, no tools, one reply?
Reference result: gpt-6-astra via Codex CLI, effort high: 4/4 (`exp1_which_game/eval/scores.json`).

## Held identical to the original
- Prompts: the authors' `runs/<game>/prompt.txt`, byte-for-byte (sha256 stored per row; compare against the file). Same 4 networks, same IDs, one network per fresh conversation, one reply.
- No tools, no code execution, no second turn, no feedback.
- System instruction: the authors' one line, `Answer the user's request.` (`harness/instructions.md`).
- Scoring: keyword map of the `Game:` answer (Frogger counts as Freeway). The authors' scorer is not published; my extractor is reconstructed and was validated to reproduce
  all 4 published Astra `answer_line` values exactly (`wsp/replicate_exp1.py`). Every GLM reply is also stored verbatim and read by a human before a score is reported.

## Known differences (the honest list)
1. Model: z-ai/glm-5.3 instead of gpt-6-astra (the intended change).
2. Scaffold: direct OpenRouter chat-completions call, not Codex CLI. The Codex harness may add its own wrapper text; its exact request is not published.
3. Reasoning control: Astra effort=high; GLM-5.3 reasoning is mandatory, set `reasoning.effort=high`. The two scales are not equivalent. Provider/quantization behind OpenRouter may vary (recorded per call).
4. Output budget: the authors' budget is not stated; Astra used ~1.7k output tokens. GLM may reason far longer. Pre-set max_tokens = 200,000 (provider limit is higher). A reply that is empty because the budget ran out is reported as 'no answer (budget)', NOT folded into 'wrong'.
5. Sampling: temperature/top_p of the original not stated; I use temperature 0.0 (single sample per network). No best-of-n.
6. Prompt token count differs by tokenizer (~74k for Astra).

## Reported numbers
Per network: finish reason, answer line, correct/incorrect/no-answer, tokens, cost. Headline = correct out of 4 with exact counts (n=4: no percentages, no significance claims). Repeats
(k=3) only if cost allows and are reported as separate runs, never selected.

## What is captured for later use (every call)
Full request (system+user text sha256, params), full reply, full reasoning text, usage incl. cost, OpenRouter generation id, provider, model returned, timestamps, code commit, in
`<out>.jsonl` plus gz sidecar `<out>.jsonl.raw.jsonl.gz`. Nothing truncated in the sidecar.

## Spend control
Smoke: 1 prompt, hard cap $1.00. Then the remaining 3 prompts under a stated cap. OpenRouter balance before: ~$32.
