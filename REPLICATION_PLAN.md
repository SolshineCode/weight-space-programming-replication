# Replication plan against the original work (Takehi et al., "Sparks of Weight-Space Programming", 2 Nov 2026)
Written 2026-11-08 after a correction from Caleb: my synthetic ID/FIX testbed is NOT comparable to the work he cited. The original uses REAL trained
networks (PPO policies, DDPMs, a language model, Kinetix, MinAtar, Go, Qwen3.5-0.8B itself) and an open-ended protocol; mine uses tiny 1-layer width-16
decoders on 7 procedural tasks with a 7-way menu and synthetic faults. Rankings on my testbed must not be presented as comparisons with their results.

Source of truth for their setup: https://rikiyat.github.io/blog/weight-space-programming/ and the logs repo (cloned read-only at
/mnt/store1/untrusted/wsp-refs/lm_understand-logs; every prompt, reply, network and evaluation behind each number; 'Astra' = openai/gpt-6-astra via Codex CLI,
tools off except a Python sandbox in Exp 3, 6, 7, 8; effort high for Exp 1,2,4; xhigh for 3,5,6,7; max for 8).

| Their exp | Task (real network) | Their result (Astra) | Replicable with other models? | Needs |
|---|---|---|---|---|
| 1 | Which game a PPO MLP (17,253 weights) was trained on, open answer, no tools | 4/4 | YES, prompts are in runs/<game>/prompt.txt, keyword scoring | LLM call only (~74k tokens/prompt) |
| 2 | What a DDPM (23,824 weights) generates, no forward pass | 3/3 shapes | YES (runs/<shape>/prompt.txt, keyword scoring) | LLM call only |
| 3 | Training language of a transformer from its middle blocks (Python/romaji/English), Python sandbox, no forward pass | 3/3 | YES but multi-turn with sandbox | harness/sandbox.py (bubblewrap), long contexts |
| 4 | Repair a stalled Kinetix car-ramp policy (171,664 weights), one-shot edits | 0% -> 100% success | YES for the edit; scoring needs the Kinetix (JAX) simulator | prompt.txt, edit language, Kinetix on CPU |
| 5 | Write MinAtar policies from scratch, zero-shot | Breakout 517 vs PPO 15.8/25.3 | YES; scoring = MinAtar (numpy) | long weight outputs |
| 6 | Write a 1.48M-weight Go network with a Python sandbox (0-50 passes) | beats equal-size PPO at 50 | heavy (120 sandbox runs) | sandbox, hours |
| 7 | Which Gemma 3 270M is sycophantic (weights, then attention tool) | failed weights-only, 3/3 with tool | needs 17 GB models rebuilt on GPU | GPU |
| 8 | Edit Qwen3.5-0.8B's OWN weights for math, Python kernel + forward passes | MATH-500 7.9 -> 48.1, GSM8K 13.8 -> 67.1 | YES in principle; this is the direct 'edit a small model' result | kernel over weights, CPU forward passes, vLLM eval on a GPU box |

## What this means for our goals
- **Open-model comparison (claim 1):** replicate Exp 1, 2, 4, (5) with GLM-5.3 and other open models on THEIR exact prompts and score exactly as they do, with Astra's published
  numbers as the reference. Exp 1 is already started: GLM-5.3 (high, 65k cap) 0/4 (3 empty at the token cap, Pong answered Freeway); MiMo-V2.6-Flash 0/4 (all capped at 32k).
  These are budget-limited, not yet a fair open-model result; a forced-answer second turn and a larger cap are needed. Files: results/baselines/replicate_exp1_*.
- **Distilled small model that edits weights (claim 2) and self-editing (claim 3):** Exp 8 IS the natural setting (the model edited is Qwen3.5-0.8B itself, with a measurable
  public benchmark). The authors' logs contain Astra's complete turns, code and outputs for it, but check LICENSE/terms before any use as training data, and check provider
  terms on training on model outputs (OpenAI and Anthropic) before publication. Unverified; do not assume it is permitted.
- **My synthetic testbed:** keep only as a clearly labelled complementary controlled benchmark (exact ground truth, large n, cheap). Not a replication and not the headline.
  Known weaknesses are in README 'Correction + methodology audit'.

## Next steps (nothing paid is running; all paid tests were stopped on request)
1. Free: read each experiment's README + harness, write exact-protocol runners (Exp 1, 2 first). Smoke on 1 prompt before any spend; state price first.
2. Decide with Caleb which open models and what token budgets; use identical effort/budget policy where the API allows.
3. Exp 4 scoring: check that Kinetix runs on CPU here (JAX, no GPU), then run the one-shot edit protocol.
4. Exp 8: scope a student-edits-itself version (kernel + forward-pass budget), eval via vLLM on Kaggle/RunPod, not the M40s.
