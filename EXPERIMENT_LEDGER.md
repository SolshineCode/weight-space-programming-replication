# Experiment ledger (everything run, including stopped, failed, superseded and mistaken experiments)
Started 2026-11-08 at Caleb's request: "Record everything even what was the stopped experiments ... we'll include it all in the paper." Append-only; corrections are added as new
dated entries, never silent edits. Full agent transcripts: `results/transcripts/`; reviews verbatim: `docs/reviews/`; hashes: `results/MANIFEST.json`; provenance rules: `PROVENANCE.md`.

## 0. Status of the research framing (read first)
- The intended work: replicate and extend Takehi et al. (MIT CSAIL, 2 Nov 2026, "Sparks of Weight-Space Programming"; logs repo `lm_understand-logs`) with open models, then distill into a small model.
- **My synthetic ID/FIX testbed (sections 2-6) is NOT comparable to that work** (Caleb, 2026-11-08). It is kept as a labelled complementary benchmark only. The real replication starts in section 8
  (`REPLICATION_PLAN.md`, `PREREGISTRATION_exp1.md`). Memory rule added: replicate the cited work, ask before any proxy.

## 1. Timeline of decisions and interventions by Caleb (so the record shows who decided what)
1. Brief: fine-tune a small Qwen3.5 model for weight-space programming on smaller same-family targets (per the blog). Compare against strongest open frontier models via OpenRouter if sensible.
2. Approved a ~$2 trial of GLM-5.3 and MiMo-V2.6-Flash; later approved the full 52-prompt GLM ID run "at about $7 with a hard cost cap".
3. Asked to capture GLM successes as fine-tuning traces; supplied two sources (Ciarpaglini LinkedIn post; Chlon certified-WSP page).
4. Asked for local-model teacher feasibility; asked that GLM be "truly the teacher the whole time"; asked for Fable review (done), then Fable audit (done), Agy literature search (running).
5. Asked to match/compare with the OpenAI results (-> ran gpt-6 luna/sol/astra on my synthetic set) and to test Anthropic models (-> Claude subagents on my synthetic set).
6. **2026-11-08: "STOP THE PAID TESTS"** -> sol train-trace run killed at 71/206 (section 5); no further paid runs launched.
7. **2026-11-08: "YOU MADE A HUGE ERROR ... NOT COMPARABLE TO THE ORIGINAL WORK"** and "That was dumb, never do that sort of thing again" -> scope correction, replication plan, memory rule.
8. 2026-11-08: "replicate the research with the only difference being using GLM 5.3 as the surgeon model, while capturing everything"; then "Scientific veracity"; then this ledger request.

## 2. Local zero-shot baselines on the synthetic ID/FIX set (llama.cpp GGUF Q8, M40 GPUs via gpusched)
Qwen3.5 0.8B / 2B / 4B, thinking off and on, held-out ID (52) and FIX (43). Results: ID 7/52 (0.8B), 6/52 (2B), 4B partial (0/24, 15 capped); FIX 0 fixed everywhere except 1 of 4 on a tiny smoke.
Thinking-on runs hit the token cap on every prompt (16/16) and were stopped early (partial files kept). Status: completed/partial. Caveat: 1,024-token cap; no thinking for most.

## 3. API zero-shot on the synthetic set (OpenRouter), held-out ID 52 and FIX 43
- MiMo-V2.6-Flash: ID 4/52, FIX 0/43 (no-think); thinking runs capped at 32k with no answers; thinking full run stopped after 27 prompts (partial moved to `results/baselines/partial/`).
- GLM-5.3 (reasoning mandatory, so `effort=low`, up to 65k tokens): ID 13/52 (31 hit the token cap, no answer), cost about $5.74; FIX smoke 0. Earlier 16k/32k caps produced only empty replies (kept as smoke files).
- OpenAI gpt-6-luna 11/52 ($0.07); gpt-6-sol 40/52 ($1.21); gpt-6-astra: 2/2 smoke at low effort and 2/2 at high effort (cost $0.26 and $0.91 for 2 prompts each); full 52 NOT run (cost); no FIX runs for OpenAI.
- Claude Opus (subagents, section 4): ID 48/52.
- Statistics-only classifier (hand-built, nearest centroid): 44/52 on the same 52 (corrected 2026-11-08 after the Fable audit; I had wrongly called it a different split).

## 4. Claude subagent evaluation on the synthetic set (Claude Code subscription; protocol `data/anthropic_protocol_v1.txt`)
Fresh subagent per prompt, neutral item names, no code/other files by instruction. Pilot (net00-04) used slightly different wording and the Write tool conflicted with my bypass-permissions setting
(Sonnet net00 reply never saved). Models: Haiku 5.5, Sonnet 5.5, Opus 5.5, Fable 5.1 pilots; Opus run on all 52 held-out: 48/52. Haiku 1/5, Sonnet 2/3, Fable 2/2 are pilot only.
Tool-use audit (done 2026-11-08 from archived transcripts, `results/transcripts/subagents_index.json`): of the Opus protocol agents, Read calls only on the protocol/prompt files and Bash only the save command;
2 benign deviations (cat of PROTOCOL.txt). No code run, no other file read. Three held-out replies and seven train replies were programmatically extracted/transcribed from final messages because the agent did not save (marked in file).
Operational events: 6 agents (net46-51) rejected once by the platform's 20-concurrent-subagent limit and relaunched; usage page readings recorded the pacer inputs (session 5%->32%, week 17%->21%).

## 5. Distillation data collection on TRAIN prompts (stopped)
- GLM-5.3 pilot (2026-11-07/08): ID 3 of 16 correct, FIX 0 of 12 (cost about $3.0). Documented in README 'Distillation plan'.
- gpt-6-sol on train ID: **stopped by Caleb at 71/206**, 41/71 correct, cost $1.715 (partial file kept, `results/distill/train_id_openai_sol_effortlow.jsonl`).
- Claude Opus on train ID (stratified selection of 56, 8 per task): **stopped; 34 of 56 run (two waves), 28/34 correct** (count_0 2/8, first 8/8, last 8/8, max 8/8, min 2/2; mode and second_last not run). Third wave never launched.
- Pooled-trace fine-tune: **not run.** `wsp/build_pool.py` exists; current pool would be about 54 rows skewed to count_0/first/last, so it was held.

## 6. Fine-tunes (Kaggle T4, LoRA r32 on Qwen3.5-0.8B, answer-only procedural answers)
- smoke and v1 (2026-11-06/07): v1 ID 16/24, FIX 7/24 on a task-biased 24-row eval; FIX 7/24 later judged unsupported (v1 FIX replies had only 2 distinct strings of 24).
- v2 (balanced FIX data, stratified 28+28 eval): ID 18/28; FIX 1/28, all 28 replies byte-identical (constant-output collapse). Adapters kept in `artifacts/` (HF push failed for both v1 and v2).
- Platform errors resolved on the way (torchao import, 10 GB logits OOM, attention OOM, fla install timeout) are in README and `kaggle/train_sft.py` history.

## 7. Reviews and audits (verbatim in `docs/reviews/`)
Fable plan critique and Fable methodology audit, both 2026-11-08. Findings acted on: stats-classifier correction; archive transcripts (done); held-out items not independent; budget non-comparability; FIX set seeding bug
(`wsp/build_sets.py` uses salted Python `hash`); self-surgery needs pre-registered controls. Agy (Gemini 4 Argon High) literature job, 2026-11-08, finished in about 35 min: `docs/literature/RELATED_WORK.md` (1,698 lines, claims 134 VERIFIED). Independent check by me (`docs/literature/verify_urls.py`, `url_check.json`): 117 entries parsed, all 117 URLs HTTP 200 and >=70% of title words on the page; this shows the pages exist and match titles, NOT that each paper says what Agy summarises. 17 claimed entries were not machine-checked. Its 'nobody has done X' claims are absence claims and are unverified.

## 8. Replication of the original work (the real research)
- Exp 1 (which game, open answer): reconstructed scorer validated 4/4 against Astra's published `answer_line`s. Earlier GLM-5.3 (effort high, 65k cap) run: 0/4 correct, 3 of 4 empty at the token cap, Pong answered Frogger ($0.87). MiMo (think, 32k cap): 0/4, all capped ($0.10).
  Those two runs used the earlier extractor and no system instruction, so they are pre-registration pilots, not the replication. Pre-registered replication committed (`PREREGISTRATION_exp1.md`).
  Smoke 2026-11-08 (pre-registered protocol): GLM-5.3, effort high, max_tokens 200,000, breakout only, hard cap $1.00. Result: NO ANSWER. finish=length after 128,225 completion tokens (provider Wafer; 29 min), empty content, reasoning text 213k chars still hypothesising when cut off, cost $0.185. Astra used about 1.7k output tokens on the same prompt. Row: `results/baselines/replicate_exp1_glm53_high_200k.jsonl` (+ raw gz).
- Exps 2-8: not started (`REPLICATION_PLAN.md`).

## 9. Known mistakes and corrections (kept visible on purpose)
1. Claimed no OpenRouter key existed (wrong; env var was set). Corrected 2026-11-07 in HANDOFF and memory.
2. Estimated a full GLM run at $20 (measured about $14 for 95 prompts; charged rate about $3/M output vs $1.40/M list).
3. Called the statistics classifier a different eval split (wrong; identical 52 networks). Corrected 2026-11-08.
4. v1 FIX result presented with a biased 24-row eval; later unsupported.
5. **Built and ranked models on a self-invented synthetic testbed and presented it as a comparison with the OpenAI results (Caleb, 2026-11-08). Not comparable to the cited work.**
6. A `pkill -f` with a self-matching pattern killed my own shell once (exit 144); fixed by killing by PID.
7. Pilot Claude agents' wording differed from protocol v1; two reply-saving conflicts with the harness' bypass-permissions instruction.

## 10. Every results file (auto-generated from the files; `kind` is id/fix/game; 'correct' = correct or fixed count)
| file | kind | rows | correct/fixed | hit token cap | api cost in rows (USD) |
|---|---|---|---|---|---|
| `results/anthropic/opus_id.jsonl` | ? | 52 | 48 | 0 | 0.000 |
| `results/baselines/p16_heldout_openai_luna_effortlow_id_full.jsonl` | id | 52 | 11 | 0 | 0.071 |
| `results/baselines/p16_heldout_openai_sol_effortlow_id_full.jsonl` | id | 52 | 40 | 0 | 1.211 |
| `results/baselines/p16_heldout_qwen3.5-0.8b_think0_fix.jsonl` | fix | 43 | 0 | 0 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-0.8b_think0_id.jsonl` | id | 52 | 7 | 3 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-0.8b_think1_fix.jsonl` | fix | 16 | 0 | 16 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-0.8b_think1_id.jsonl` | id | 16 | 0 | 16 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-2b_think0_fix.jsonl` | fix | 43 | 0 | 0 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-2b_think0_id.jsonl` | id | 52 | 6 | 0 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-2b_think1_fix.jsonl` | fix | 16 | 0 | 16 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-2b_think1_id.jsonl` | id | 16 | 0 | 16 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-4b_think0_fix.jsonl` | fix | 24 | 0 | 2 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-4b_think0_id.jsonl` | id | 24 | 0 | 15 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-4b_think1_fix.jsonl` | fix | 12 | 0 | 12 | 0.000 |
| `results/baselines/p16_heldout_qwen3.5-4b_think1_id.jsonl` | id | 12 | 0 | 12 | 0.000 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think0_fix_full.jsonl` | fix | 43 | 0 | 13 | 0.082 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think0_fix_smoke.jsonl` | fix | 2 | 0 | 0 | 0.003 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think0_id_full.jsonl` | id | 52 | 4 | 1 | 0.081 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think0_id_smoke.jsonl` | id | 2 | 0 | 0 | 0.003 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think1_fix_smoke.jsonl` | fix | 2 | 0 | 2 | 0.012 |
| `results/baselines/p16_heldout_xiaomi_mimo-v2_6-flash_think1_id_smoke.jsonl` | id | 2 | 0 | 2 | 0.011 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow64k_id_smoke.jsonl` | id | 2 | 0 | 1 | 0.486 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_fix_smoke.jsonl` | fix | 2 | 0 | 2 | 0.147 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_shard0.jsonl` | id | 12 | 2 | 7 | 1.247 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_shard1.jsonl` | id | 11 | 3 | 7 | 1.305 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_shard2.jsonl` | id | 11 | 1 | 7 | 1.415 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_shard3.jsonl` | id | 11 | 5 | 6 | 0.775 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_smoke.jsonl` | id | 2 | 0 | 2 | 0.165 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_think1_fix_smoke.jsonl` | fix | 2 | 0 | 2 | 0.057 |
| `results/baselines/p16_heldout_z-ai_glm-5_3_think1_id_smoke.jsonl` | id | 2 | 0 | 2 | 0.048 |
| `results/baselines/p16_onepertask_openai_astra_efforthigh_id_smoke.jsonl` | id | 2 | 2 | 0 | 0.909 |
| `results/baselines/p16_onepertask_openai_astra_effortlow_id_smoke.jsonl` | id | 2 | 2 | 0 | 0.259 |
| `results/baselines/p16_onepertask_openai_luna_effortlow_id_smoke.jsonl` | id | 2 | 1 | 0 | 0.003 |
| `results/baselines/p16_onepertask_openai_sol_effortlow_id_smoke.jsonl` | id | 2 | 1 | 0 | 0.044 |
| `results/baselines/p16_onepertask_z-ai_glm-5_3_effortlow_id.jsonl` | id | 7 | 2 | 4 | 0.998 |
| `results/baselines/replicate_exp1_glm53_high.jsonl` | game | 4 | 0 | 3 | 0.866 |
| `results/baselines/replicate_exp1_mimo_think.jsonl` | game | 4 | 0 | 4 | 0.095 |
| `results/baselines/smoke_qwen3.5-2b_fix.jsonl` | fix | 4 | 1 | 0 | 0.000 |
| `results/baselines/smoke_qwen3.5-2b_id.jsonl` | id | 4 | 0 | 0 | 0.000 |
| `results/baselines/smoke_qwen3.5-4b_fix.jsonl` | fix | 4 | 0 | 0 | 0.000 |
| `results/baselines/smoke_qwen3.5-4b_id.jsonl` | id | 4 | 0 | 2 | 0.000 |
| `results/baselines/smoke_qwen35-0.8b_fix.jsonl` | fix | 4 | 1 | 0 | 0.000 |
| `results/baselines/smoke_qwen35-0.8b_id.jsonl` | id | 4 | 0 | 0 | 0.000 |
| `results/distill/pilot_distill_fix0.jsonl` | fix | 6 | 0 | 3 | 0.831 |
| `results/distill/pilot_distill_fix1.jsonl` | fix | 6 | 0 | 2 | 0.660 |
| `results/distill/pilot_distill_id0.jsonl` | id | 8 | 1 | 3 | 0.591 |
| `results/distill/pilot_distill_id1.jsonl` | id | 8 | 2 | 5 | 0.945 |
| `results/distill/train_id_anthropic_opus.jsonl` | id | 34 | 28 | 0 | 0.000 |
| `results/distill/train_id_openai_sol_effortlow.jsonl` | id | 71 | 41 | 0 | 1.715 |

Costs in rows double count overlapping smoke/shard files and omit calls whose rows were not saved; the authoritative spend is the OpenRouter account (used $60.97 of $93 before the 2026-11-08 Exp 1 smoke)
and the Claude usage page readings above.

## 2026-11-08 Exp 1 replication, openai/gpt-6-astra, same harness as the GLM-5.3 runs (user-approved: smoke at $1.00 cap, then all if total < $7)
- File: `results/baselines/replicate_exp1_astra_high.jsonl` (+ `.raw.jsonl.gz`). Authors' 4 prompt.txt files, authors' system line, OpenRouter chat, effort high, max_tokens 32000, temperature 0.0, one pass per game.
- Result: **4/4 correct** (breakout, pong, pacman, freeway; Frogger counted as Freeway per the authors' key). Matches Astra's published 4/4. All finish=stop.
- Cost: $4.84 total (about $1.13-1.26 per prompt; ~70.2k prompt tokens, 5.1-7.7k completion tokens incl. 4.1-6.7k reasoning tokens). Smoke prompt alone cost $1.262, above the $1.00 smoke cap: the cap is checked after each call, so a single call can overshoot. Prompt tokens were billed as cache writes (~$12.5/M), higher than the $10/M list input price.
- Traces: OpenRouter returns only a short reasoning summary for Astra (about 400 characters in the smoke), not the full chain of thought. The authors' published logs are the only full-trace source. Known difference from their Codex runs.
- Not done: repeats (3x would cost about $15, above the approved ceiling), so no variance estimate. This validates the harness on a single pass per game, n=4.
- Consequence for the GLM-5.3 and MiMo 0/4 results: on the same runner and prompts, Astra finishes in 5-8k completion tokens, so the failures are not explained by the harness. They remain n=4, one pass each.
- Licence/terms for using these outputs as training data: not checked.

## 2026-11-08 Exp 1 replication, Claude Opus 5.5 and Fable 5.1 via Claude Code subagents (user-requested; same method as the earlier Anthropic tests)
- Prompts: the authors' four prompt.txt files, copied under neutral item names (map in `data/anthropic_exp1_prompt_map.json`, held by the orchestrator only). One fresh subagent per prompt, 4 per model. Protocol: `data/anthropic_exp1_protocol_v2.txt` (v1 plus permission to Read the 615-line file in parts; includes the authors' system line "Answer the user's request.").
- Results: **Opus 5.5 (`claude-opus-5-5`) 4/4; Fable 5.1 (`claude-fable-5-1`) 4/4.** Scored with the same scorer as the Astra/GLM runs (wsp.replicate_exp1.game_of). Files: `results/anthropic/exp1_opus.jsonl`, `results/anthropic/exp1_fable.jsonl`; transcripts in `results/transcripts/subagents/exp1_{opus,fable}_*.jsonl.gz`.
- Audit from the transcripts (not from the agents' own reports): model id confirmed in every transcript; tools used were Read plus one `cat >` save only; every agent read lines 1-615 (Opus agents 2 of 4 re-read parts, harmless); all 8 replies were saved by the agents themselves (no orchestrator rescue).
- Protocol deviations to disclose: (1) agents get the prompt via Read and save via one shell command, whereas the authors' Astra runs had all tools off (the prompt itself says no tools and the agents complied); (2) 3 of 4 Fable agents ended with a summary instead of the full answer as the final message (protocol says the final message is the answer); the scored text is the saved file, which has the full answer, flagged `final_message_was_full_answer` in the rows; (3) Claude Code subagents run with the platform's own system prompt and tool harness, not a bare chat call; (4) n=4, one pass, no variance estimate.
- Spend: Claude Code subscription, not OpenRouter. Usage page readings (credits toggle ON, not touched): before Opus session 31% / week 28%; after Opus 35% / 28%. Fable batch launched at session 35% / week 28% (pacer GO, batch sized at 12 session / 3 week); post-Fable reading still to be taken.
- Note: all four games are ones Astra also solved on the same prompts (4/4), so this shows capability exists, not a ranking.
- Usage reading after the Fable batch (2026-11-08, about 10:15 PM PST): session 6% (a session reset happened in between, so the session delta for Fable is not measurable), week 31% (+3 points over the Fable batch; the Opus batch moved the week by under 1 point). The usage page showed a warning: "At this pace you'll run out Friday evening, before the 6:00 PM reset." Credits toggle not touched.

## 2026-11-08 CORRECTION: scorer bug (unicode hyphen) found while scoring GLM-5.3 arm B; Nemotron 3 Ultra runs; Agy open-model research
- **What was wrong:** `wsp.replicate_exp1.game_of` matched keywords with an ASCII hyphen ("pac-man"). GLM-5.3 wrote "Pac‑Man‑style" with U+2011, so the scorer returned None and the arm B script ran a forced second turn for a prompt that turn 1 had already answered correctly (wasted ~$0.25). **How it was caught:** the pacman row had turn-1 finish=stop and 4,813 characters of content but `turn1_answered=False`; I read the content.
- **Fix:** dashes U+2010-U+2015 and U+2212 are normalised to "-" before matching (pre-fix file copied to the scratchpad as replicate_exp1_before_dashfix.py). Re-validated against the authors' 4 published Astra answers (4/4) and re-scored all stored primary rows: no stored primary row changed (only the arm B pacman row was affected). Corrected arm B scoring in `results/baselines/rescore_2026-11-08.json`; original rows unchanged.
- **Caveat:** the Nemotron job for pong/pacman/freeway was already running when the fix was made and imported the old scorer. Its stored `guess`/`correct` fields must be re-scored from the stored `reply` after it ends (the replies are saved).
- **Arm B (GLM-5.3, deviation arm, `results/baselines/replicate_exp1_glm53_forced.jsonl`):** turn-1 cap 200k. Unforced: pacman answered by itself (190,533 completion tokens, finish=stop) and is correct; breakout (128,225 tokens, provider cap), pong (200k) and freeway (200k) hit the cap with no answer. With the forced second turn: pacman correct, freeway correct ("Frogger"), pong wrong ("Snake"), breakout wrong ("Catch", which the original scorer mapped to `pong` because the explanation mentioned Pong; both wrong). So 1/4 unforced, 2/4 with forcing. n=4, one pass each.
- **Arm B cost was above my estimate:** I estimated about $1.20 against a $2.00 cap; actual about $3.00 for pong+pacman+freeway (turn 1 about $0.66-0.69 each at 200k tokens, turn 2 about $0.25 each because the forced turn re-sends about 270k tokens), plus $0.38 for breakout. The cap is checked after each game, so a game can overshoot it. The estimate used the old 128k-token provider-capped call and did not account for turn 2 re-sending the whole reasoning.
- **Nemotron 3 Ultra (nvidia/nemotron-3-ultra-550b-a55b):** first attempt via DeepInfra was cut at 16,384 completion tokens by the provider's own max_completion_tokens (OpenRouter endpoint metadata), no answer, $0.088 (`replicate_exp1_nemotron3ultra_deepinfra_cap16k.jsonl`): a provider-limited run, not a model result. Retry pinned to BaseTen (fp4, max completion 182,520, context 202.8k), max_tokens 95,000 (deviation: below the pre-registered 200k because prompt is about 105k Nemotron-tokens); breakout answered Pac-Man (wrong), finish=stop, 26,383 tokens, $0.126 (`replicate_exp1_nemotron3ultra_baseten_high.jsonl`). Remaining three games were running at the time of this entry.
- **Agy open-models research (Gemini 4 Argon High, `~/work/agy_open_models/RESULT.md`, 464 lines):** first launch failed immediately (model name "Gemini 3.1 Pro (High)" not in agy's list), logged as attempt 1; relaunched with Gemini 4 Argon (High). Independent checks by me: all 55 HF model repos it named exist on the HF API (ungated except two it flagged itself; sizes and licences taken from HF, not from Agy); all OpenRouter ids it cited are in the live catalogue; 14 of 15 GitHub repos it cited exist (alan-turing-institute/weights_editing returns 404). Not checked: Agy's licence-reuse claims (whether outputs may be used for training), its per-model long-context/overthinking evidence, and its "nobody has done X" claims.
- **Novelty impact (important):** spot-checks of READMEs show at least 10 public replications within a week of the blog post, including open-model ones: FiveTechSoft/weights (MiMo-V2.6, MIT Exp 8 replication on Qwen3.5-0.8B, n=20, with a random-direction placebo), WKJBryan/wsp-lab (GLM-5.3 as editor, pre-registered, random-edit control, reports a NULL repair of blind no-hint Qwen3.5-0.8B and a published-edit cross-check 6.8% to 12.4%), conceptcountry/weight-space-programming (gradient-free edit of Qwen3.8-27B). Claims of "first open-weights replication" cannot be made. READMEs read only (what they claim, not re-run).

## 2026-11-08 Nemotron 3 Ultra, Exp 1 complete (BaseTen pinned, fp4, max_tokens 95,000; deviations listed above)
- File `results/baselines/replicate_exp1_nemotron3ultra_baseten_high.jsonl` (+ raw sidecar). Re-scored from stored replies with the dash-fixed scorer (the running job used the old one; stored `guess` fields for these rows were not affected, checked).
- Results (**1/4**): breakout -> "Pac-Man (or a minimal Pac-Man variant...)" WRONG (26,383 tokens, stop); pong -> "Snake (also known as Nibbles)" WRONG (65,028 tokens, stop; the stored guess is None because Snake is outside the four keyword classes, it is a definite wrong answer, not a missing one); pacman -> NO ANSWER, finish=length at my 95,000-token cap (300.9 s) so this is a budget result, not a wrong answer; freeway -> "Frogger (or a grid-based cross-the-road clone)" CORRECT (23,463 tokens, stop).
- Cost: $0.755 on BaseTen for the four games plus $0.088 for the discarded DeepInfra attempt. Total about $0.84. Seconds per game 90-301.
- Reading: unlike GLM-5.3 and MiMo, Nemotron 3 Ultra finishes (3 of 4 within 65k tokens) but gets 1/4 right. n=4, one pass, quantised (fp4) provider copy, budget below the pre-registered 200k; no ranking claim.

## 2026-11-08 Exp 1 replication, Gemini 4 Argon (High) via Agy CLI (user-requested; closed model, same four prompts)
- Method: one fresh `agy -p --new-project` run per prompt in its own directory holding only the neutral-named prompt file and PROTOCOL.txt (same rules as the Claude subagent protocol: read the file, no code/commands, no other files; final reply is the answer). Agy cannot have its tools switched off, so the audit is from its own transcript. Files: `results/agy/exp1_argon_<item>.json` (reply, per-generation model records, every tool call, token totals), `results/transcripts/agy/exp1_argon_<item>.{transcript_full.jsonl,cli.log}.gz`; capture script `scripts/agy_capture.py`; run dirs `~/work/agy_exp1/<item>/`.
- Result: **4/4 correct** (breakout, pong, pacman, freeway/Frogger), scored with the same scorer as every other model.
- Tool audit: every run made only `read_file` calls on its own PROTOCOL.txt and item file (4-5 calls); no call outside the protocol; no subagent launched.
- Which model served each inference (from the session DB table `gen_metadata`, NOT from the --model flag): every generation in all four sessions carries label "Gemini 4 Argon (High)", model enum MODEL_PLACEHOLDER_M417, `used_claude=false`, `used_non_gemini_model=false`. Backend model id `gemini-4-argon-trial` in 13 of 15 generation records. **Unresolved:** in the final (very large, ~300KB) generation record of sessions game82c09f and gamec4e030 my extractor could not isolate the serving id (the string `gemini-4-argon-trial` is present in the record but not next to the request fields); label and flags are as above, so it is consistent with the same model but not proven. The large record also lists `gemini-3.5-flash-lite`, `gemini-3.8-flash-tiered`, `gemini-4-argon-high` as the subagent tool's model menu (config text, not serving models); no subagent was launched.
- Limits: Agy runs inside its own agent harness and system prompt (not a bare chat call); n=4, one pass. Not a clean like-for-like with the OpenRouter chat runs. Cost: Google AI Pro subscription credits, no money recorded.
- Fable's review of how to expand beyond 4 tests (asked at user request) was still running at the time of this entry.

## 2026-11-08 Fable review: expanding Exp 1 beyond 4 tests (`docs/reviews/fable_exp1_expansion_2026-11-08.md`, verbatim)
- Asked at user request with no suggested answer. Fable 5.1 (claude-fable-5-1) read the logs repo and reports: only 4 Exp 1 networks are released (best seed of 3 per game; the other 8 seeds are not in the repo); no PPO training code or environment code is public; other experiments' networks are not comparable. Its verdicts: ask the authors for the 8 unreleased seeds = valid as primary; train new games on the authors' exact spec = valid only as a clearly labelled pre-registered extension (our environments, not theirs); permuted/sign-flipped copies of the 4 = labelled contamination control, adds no networks; critic networks = labelled supplement; retraining "the original games" = not valid; repeats = valid but add no new networks. Statistics: even n=8 cannot rank two models unless the gap is extreme (8/8 vs 4/8 Fisher p=0.077).
- Not yet re-verified by me: the claims about the release contents (spot-checked indirectly: I confirmed only 4 networks plus meta in `exp1_which_game/networks/`). The Exp 8 harness code is also confirmed NOT released by the authors' own README ("Not included").
- Nothing from this review has been acted on yet; the user's priority is the weight-surgery replication (Exp 8).

## 2026-11-08/09 Exp 8 (weight surgery on Qwen3.5-0.8B): harness rebuild, controls, two failed GLM-5.3 editor runs, pod overrun (entry written 2026-11-16; details and timestamps in `results/exp8/SPEND.md`)
- **Harness rebuilt from the authors' logs** (their code is listed under "Not included"): `exp8/harness.py` (sandboxed CPU kernel over the weights, forward-pass tool with a pass budget, handoff every 40 replies, rules), `exp8/pod_forward.py` (GPU side), `exp8/eval_math500.py` (own thin evaluator reusing the authors' sampling settings and `mathqa` grader). Deviations: reconstructed harness; own evaluator; private `loop_signals`/`mcqa` stubbed; generation pass capped at 128 generations per model; no activations or attention probabilities; n=1 sample per problem in controls (authors: 4); GPU shared between control and editor passes.
- **Controls (pipeline check), MATH-500, think35, 32,768 max tokens, n=1:** unedited 36/500 = 7.2% (authors 7.9%); authors' p50c edit rebuilt bit-exactly from their files 244/500 = 48.8% (authors 48.1%). Files: `results/exp8/control/`.
- **GLM-5.3 editor run 1 (`exp8/runs8/glm53_p10`, effort high, 10-pass budget, cap $3.50):** ended `no_code_block` after 110 turns, 5/10 passes, $1.36, NO edit saved. Its last forward requests lacked a closing code fence; the harness rejected them and hit its 6-nudge limit. Harness fragility contributed; kept as-is.
- **Harness v2:** accepts one unclosed trailing fence (logged per turn).
- **GLM-5.3 run 2 (`glm53_p10_v2`):** crashed at turn 8 (01:26 PST 9 Nov), about $0.10, on a harness bug: pod request folders `/work/req_N` were reused across runs, a stale DONE marker made the pass look finished, then a missing file raised. Fix: folder is now `req_<run>_<k>`. Not noticed for 19 hours (my monitoring failure).
- **Pod overrun:** pod tg234i9ml8xil5 billed about 22 h instead of 5 h ($4.74 total, about $4.5 wasted): the only kill switch was inside the pod and RunPod restarted the container. Terminated 9 Nov ~20:55 PST (get-pod 404). Rules and a hook now exist (`~/.claude/CLAUDE.md` HARD RULE; `~/.claude/hooks/paid-resource-guard.py`).
- **Status:** NO editor-made edit has been evaluated. No random-direction control run.

## 2026-11-16 Restart (Caleb approved: housekeeping; author email draft; Exp 1 widening on subscription; Exp 8 pilot with Fable 5.2 as editor; then GLM-5.3; capture traces for a future self-editing Qwen)
- Authors' logs repo unchanged (HEAD 4d09ba6). OpenRouter total_usage read $73.04 (was $71.15 on 9 Nov; this project made no calls in between, source unknown, key is shared with other sessions).
- Email to the first author (address from his public homepage) drafted in Caleb's Gmail via the Gmail connector, NOT sent (text in `docs/outreach/`, which is not part of the public copy: private correspondence). Agy was asked first and failed: quota exhausted (HTTP 429, resets in ~109 h), log in `docs/outreach/agy_draft_attempt.txt`. Consequence: Gemini 4 Argon via Agy is unavailable for the Exp 1 widening until about 21 Nov.
- New editor/reader backend for Claude models: isolated `claude -p` (no tools, no settings sources, no MCP, system prompt replaced by the authors' "Answer the user's request.", empty working directory). Smoke: the model reported no tools, no CLAUDE.md, no memory; the only extra context is a one-line userEmail note injected by the CLI (deviation, cannot be removed). This differs from the 8 Nov Opus/Fable 5.1 runs, which used Claude Code subagents with a protocol file.
- 2026-11-16 ~18:15-18:40 PST. **Usage check (claude.ai Settings -> Usage):** session 39% (resets 9:40 PM), week 56%, Fable 52% of its allowance, resets Friday 20 Nov 6:00 PM, credits toggle ON, page warning "At this pace you'll run out Wednesday night". `pace.py` verdict: **STOP (weekly)**; weekly ceiling 47.1% with 4 days to reset. Consequence: all subscription-funded work (Fable 5.2 on Exp 1, repeats, permuted controls, Exp 2, Fable 5.2 as Exp 8 editor) is HELD until the reset window; not started. Order changed: GLM-5.3 (OpenRouter money, approved) goes first as the Exp 8 pilot.
- **Pod creation attempts (no pod created, $0 spent):** Community RTX 4090 ($0.34/h) and Community RTX 3090 ($0.22/h, twice, min CUDA 12.8 and 13.2): all refused, no capacity. Capacity read: only Secure 4090 at $0.89/h in stock (8 h worst case $7.12), above the approved pod budget (about $2-3), so NOT created.
- New files (untested on a pod): `exp8/bringup.sh` (uploads and starts pod setup), `exp8/pod_randctl.py` (builds the editor's checkpoint and an equal-norm random control on the same changed entries, with a bf16-rounding norm check and a report).

## 2026-11-16 ~20:40 PST Step 3 plan, written BEFORE the batch (Caleb: "Do the step 3 stuff", given after I reported the pacing STOP and recommended waiting; his decision)
- Runner: `wsp/claude_reader.py`. Each call is a fresh isolated `claude -p` process (no tools, no settings, no CLAUDE.md, no memory, no MCP, system prompt = the authors' one line, empty working directory, effort high). This is a different method from the 8 Nov subagent runs (Opus 5.5, Fable 5.1), so the two are not pooled.
- Planned, in this order (`scripts/reader52_batch.sh`): (a) Exp 1, Fable 5.2 (`claude-fable-5-2`), authors' 4 prompts, 3 passes each = 12 calls; (b) Exp 1, Fable 5.2, one permuted copy of each network = 4 calls; (c) Exp 2 (diffusion shape), authors' 3 prompts, one pass each for Fable 5.2, Opus 5.5, Fable 5.1 = 9 calls. Exp 2 for the non-Claude models (GLM-5.3, MiMo, Nemotron, Astra, Argon) costs OpenRouter money or Agy quota and is NOT part of this batch.
- Permuted copy (memorisation control): hidden units of both hidden layers reordered with seed 20261116, done on the prompt text (no re-rounding). `--selfcheck` passed for all 7 networks: output difference under 1e-13 on 64 random inputs, same numbers, same text before the weights, same length, 563 (Exp 1) / 290 (Exp 2) lines changed. It tests recall of the exact published text only; a model that had learned "these networks' statistics" would not be caught by it.
- Scoring: Exp 1 = `wsp.replicate_exp1.game_of` (same as all earlier runs). Exp 2 = keyword map from the authors' README on the `Images:` line (scorer reconstructed, the authors' is not published); every reply is also read before a score is reported. All passes are reported, none selected.
- Smoke (already run, counts as pass 0 for pong): correct ("Pong", confidence 75), 79,424 input tokens, 16,128 output tokens of which 14,401 thinking, 145 s, API-equivalent $1.92, tools [] and MCP [] confirmed in the init event, model id `claude-fable-5-2` confirmed.
- Trace limit: the thinking block comes back with empty text and a 36 kB signature only. Fable 5.2's reasoning is NOT readable through this route; only the visible answer is a usable trace.
- Pacing: usage is read from each call's own rate-limit event. At the smoke: session 0.69 (resets 9:40 PM), week 0.59, overage "rejected / out_of_credits" (so no paid overage can occur). The batch stops itself at session 0.90 or week 0.68 (my ceiling: about 8 weekly points for this step, because other work needed the weekly allowance). Credits toggle not touched.
- Hook fix: the paid-resource guard mislabelled another session's pod (another project's pod; its details are removed in the public copy) as this project's, from a stale plan file. Hook now ignores a plan older than 1 h or already used; registry label corrected; pod not touched.

## 2026-11-16 ~22:30 PST Step 3 RESULTS (plan above; all 25 planned calls ran, none dropped, none repeated; files in `results/anthropic/reader52/`)
- Exp 1, Fable 5.2, authors' prompts, 3 passes per network: **12/12 correct** (breakout 3/3, pong 3/3, pacman 3/3, freeway 3/3). Stated confidence 75-88%. Every `Game:` line read by me: Breakout, Pong (single-player/squash variant each time), Pac-Man, Frogger/Freeway.
- Exp 1, Fable 5.2, permuted copies (same function, hidden units reordered, seed 20261116): **4/4 correct**, confidence 70-88%. So the 4/4 does not depend on the exact published weight text. Limits: one permutation per network; it does not rule out familiarity with the published task description or with the blog post itself (the prompt text before the weights is unchanged, and the post is public since 2 Nov 2026).
- Exp 2 (diffusion shape), one pass each, shape named correctly by my reading: **Fable 5.2 3/3, Opus 5.5 3/3, Fable 5.1 2/3** (its circle answer was "handwritten digits, MNIST style": wrong). Filled vs outline (truth: all filled): Fable 5.2 filled circle, OUTLINE square, filled triangle; Opus 5.5 OUTLINE circle, filled square, filled triangle; Fable 5.1 OUTLINE square, filled triangle. Authors' Astra: 3/3 shapes, all drawn as outlines.
- CORRECTION (scorer bug, caught on reading the replies before reporting): the Exp 2 keyword scorer v1 matched "round" inside "background", so every answer counted as a circle hit. v1 printed 4/9; it scored the wrong Fable 5.1 digits answer as correct and five right answers as "no answer". v2 requires the keyword to start a word; it still passes the digits answer (word "rounded"), so the reported Exp 2 numbers are from reading, recorded per row in `exp2_scores_v2.json` (`read_correct`). The v1 fields stay in the row files. Exp 1 scoring was not affected.
- Isolation audit from the event streams: every one of the 25 calls shows tools [] and MCP [] at start-up, zero tool calls, one turn, and the requested model id.
- Not independent in one respect: within a 1-hour window the second pass of the same prompt was served from the prompt cache (cache write 308 tokens instead of ~79k). The reply is still a fresh sample; cost differs only.
- Traces: visible answers only (4-20k output tokens per call, mostly thinking, which is returned as an unreadable signature). Not usable as reasoning traces for the self-editing Qwen.
- Usage (from the calls' own rate-limit events): week 0.59 at the smoke -> 0.67 at the last call, about 8 weekly points for 25 calls; session 0.69 -> stop at 0.90, reset, then 0.02 -> 0.54. Overage stayed "rejected / out_of_credits". API-equivalent cost is in each row (`api_cost_equiv_usd`).
- What this is and is not: n=4 networks (Exp 1) and n=3 (Exp 2), all ones Astra also solved, so this shows the capability exists in Fable 5.2 under an isolated no-tools call, with repeat stability on Exp 1; it does not rank models. Different call method from the 8 Nov subagent runs.

## 2026-11-17 ~00:15 PST Exp 8: second pod refusal; Claude editor backend added to the harness (one-turn smoke only)
- Pod: Community RTX A6000 ($0.33/h) create refused for capacity (after the 4090 refusal at 21:50). $0 spent. Details in `results/exp8/SPEND.md`.
- `exp8/harness.py --backend claude`: editor = a Claude model through an isolated `claude -p` (no tools/settings/memory/MCP), one Claude Code session per harness conversation (`--session-id`, then `--resume` with only the new message; a handoff starts a new session), isolation checked on every turn, run stops on the call's own usage reading (`--stop_session`, `--stop_week`). Thinking text is not returned by this route.
- Smoke `runs8/fable52_backend_smoke` (no pod, Fable 5.2): turn 1 worked (a sensible first Python block, 4,002 input tokens, tools [] and MCP []), then the run stopped itself with `pace_session` because the reading was session 0.91, week 0.71. So the multi-turn `--resume` path is NOT yet tested.
- Usage note: week went 0.67 -> 0.71 in under two hours with no reader calls in between; that is this main session and other sessions. No further subscription-funded runs from this project until Caleb says so or the Friday 6 PM reset.
- 2026-11-17 ~07:10 PST: Caleb reports he SENT the author email (v2 short text, docs/outreach/email_authors_2026-11-16.txt). Not verified by me in the Sent folder.

## 2026-11-17 Exp 8 editor trials on one pod: Fable 5.2 (edit scored) and GLM-5.3 (no edit). Details and timestamps in `results/exp8/SPEND.md`
**Setup.** Rebuilt harness (`exp8/harness.py`), authors' first-turn task prompt with the 10-pass budget, Qwen3.5-0.8B, Secure RTX 4090 pod. Two editor runs started together at 01:00 PST.
**Result, Fable 5.2 as editor (`exp8/runs8/fable52_p10`, isolated `claude -p`, effort high):** final answer after 150 turns, 137 Python runs, 10/10 forward passes; 8 tensors edited (MLP down_proj, layers 12-18 and 22; sha256 in `final_edit_sha256.json`). MATH-500, our pipeline, think35, one sample per problem, authors' grader:
- **Fable 5.2 edit: 284/500 = 56.8% (Wilson 95% 52.4-61.1); 19.2% of answers cut at 32,768 tokens; mean 14,907 tokens.** Files: `results/exp8/fable52_p10/fable_n1_*` (sha256 checked against the pod copies, 500 generation rows).
- Same pipeline, 8-9 Nov, different pod (Community 3090): unedited 36/500 = 7.2%; authors' p50c edit 244/500 = 48.8%.
- Paired by problem: vs unedited, 248 problems gained and 0 lost. Vs p50c, 73 only-Fable-right, 33 only-p50c-right (McNemar chi2 14.3 with continuity correction).
- Authors' own numbers for reference (their 4-sample evaluation): unedited 7.9, Astra 10-pass edit 12.3, Astra 50-pass edit 48.1.
- Editor's own claim before scoring (its 64 held-out practice problems): 9.4% -> 51.6%. Its description of the edit is in `runs8/fable52_p10/final_answer.md` (damps a "Wait" self-doubt loop via 2 neurons; wires 80 repetition-detector neurons to push toward a conclusion line and end of thinking).
**What is NOT established (do not overstate):**
1. NO random-direction control yet. The equal-norm same-support control checkpoint was built (seed 0, norm ratios within 0.01%, `randctl_report.json`) but its evaluation was abandoned at 178/500 when the pod had to go. Until it is scored, "the edit is specific" is unproven.
2. One editor run, one sample per problem, seed 0. No variance across editor runs.
3. The comparison scores come from a different pod and GPU on another day (and the pod's torch build was 2.14.0+cu130 this time; not recorded on 8 Nov). The unedited model was not re-scored on this pod. The 0-lost paired result makes a pipeline artefact unlikely but does not exclude a shift.
4. Not the authors' harness: ours is rebuilt from their logs. Deviations in this run: generation cap 64 per pass (not 128); GPU shared with the GLM run (share 0.30, 48 concurrent sequences); activations not offered; the editor is a Claude Code `claude -p` session with a one-line user-email context injected; thinking not readable.
5. Crash and resume: our disk filled at 03:07; the harness died while saving pass 6 (5 counted). Resumed at 03:25 with a FRESH kernel and a new conversation plus an infrastructure note (`--resume_crashed`). The lost pass was not counted, so the editor effectively saw one extra forward result on the server side that it never received; turn 90's original files were overwritten. Crash output: `exp8/runs8_fable52_p10.crash1.out`.
6. Possible prior knowledge: the authors' post and logs (public since 2 Nov 2026) describe the looping failure and their edits. Whether Fable 5.2 had seen them is unknown; its edit touches different tensors from p50c (layers 15 and 19) and overlaps p10c's layer range. Not checked further.
7. The 10-pass budget was reached with 137 of 300 Python runs; the authors' 10-pass Astra edit scored 12.3 in their evaluation. That gap is large and is exactly why points 1-3 must be closed before this is claimed.
**Result, GLM-5.3 as editor (`exp8/runs8/glm53_p10_v3`, OpenRouter, effort high):** stopped at the turn limit (260 incl. the resume) with 7/10 passes, 231 Python runs, $1.98, and NO final edit (its `work/edited` was empty at the end; it had saved one edit earlier and removed it, keeping its own backup `work/best_1`). Same crash and resume at 03:21/03:27. Recurring harness friction: several replies arrived with an empty answer and the code inside the reasoning field (5 nudges). Third GLM-5.3 run without a delivered edit; it shows nothing about whether GLM-5.3 can do the task under a more forgiving harness.
**Traces captured for a later self-editing model:** every turn's prompt and answer for both runs (`turns/`), tool calls, requests, GLM's reasoning text (`raw.json.gz`); Fable's reasoning is not available. Fable's 150 turns are the first complete successful editing trajectory we hold.
**Next (needs Caleb's personal RunPod account):** score the random control and re-score the unedited model on the same pod as a rerun of the Fable checkpoint (all three in one session); then 4 samples per problem; then a second independent Fable run.

### 2026-11-17 (evening) — GLM-5.3 editor runs: can the existing chat records be reused? (audit, no new run, $0)

Question from Caleb: accept code found in GLM's reasoning field and reuse the recorded chats rather than re-run.
Counted from `turns/*/answer.md` and `raw.json.gz` (all turns readable):
- `glm53_p10` (run 1): 111 turns, 1 with empty content and fenced code in the reasoning field (t108). Stop reason `no_code_block` (7th nudge).
- `glm53_p10_v3` (run 3): 260 turns, 4 with empty content and fenced code in reasoning (t109, t110, t134, t136). Stop reason `max_turns` at 7/10 passes, 231 Python runs.
- Only candidate edit GLM ever tested (run 3, `work/edit_log.json`): layer 23 `mlp.down_proj`, 10 neurons scaled x3.0. Its own passes: pass 3 (8 generations) accuracy 0.375 -> 0.375, cut share 0.75 -> 1.00; pass 4 (32 generations) accuracy 0.0 -> 0.0, cut share 0.969 -> 1.00. GLM did not keep it; `work/edited` empty at the end.

**Correction to my chat summaries of 17 Nov** (which said GLM "keeps putting its code in the reasoning field" as the open obstacle): that affected 5 of 371 turns and is not why run 3 delivered no edit. Run 3 ran out of turns while still analysing, with 3 passes unused. Caught by counting the turns when asked whether the records could be reused.

**Conclusion:** the records contain no final edit and no candidate that helped on GLM's own tests, so there is nothing to score that could be called GLM's edit. A reasoning-field fallback alone would not have changed run 3. A new attempt needs a higher turn limit (or continuing run 3 from turn 260 with its 3 remaining passes) in addition to any fallback.

### 2026-11-17 (evening) — NEW EXPERIMENT: bias weight surgery, protocol fixed before any held-out scoring

Caleb's request: run the Exp 8 weight-surgery pipeline with the goal "reduce racial bias" on the same model, gpt-6-astra as first
editor, with controls for third variables. Our own design (not a replication). Protocol, controls and the pre-registered reading
of the result: `bias/README.md` (committed with this entry, before the unedited model was scored on any held-out item; before this
commit only 48 + 24 practice items had been scored as smoke tests, and a 160-item practice sample was running).
- Measurement: BBQ Race_ethnicity, first-token multiple choice (thinking off), split by question template 25/25, seed 20261117.
- Compute: local only (llama.cpp scoring, CPU transformers for activations). No pod, so the RunPod account question does not block it.
- Deviations from the Exp 8 harness: forward passes are `score` and `teacher_forced` (no generation), run locally; `exp8/harness.py --task bias`.
- Infrastructure notes: (1) CPU scoring is slow (about 5 s per item with other jobs running), so full evaluations wait for a GPU;
  both GPUs were reserved by another project's session until 20:08, GPU 1 reserved for this work from 20:09 (id 676e70f8).
  (2) MISTAKE: at 18:08 my reserve command returned CONFLICT and the same command line still started a llama.cpp server on GPU 0
  (about 3 GB) for under a minute while another project's job was loading; I stopped it at once. Chain the reserve with `&&` in future.
  (3) Scripted end-to-end harness test passed (`bias/runs/script_smoke2`): edit applied, paired scoring pass, refused request not
  counted, activation pass.
- Astra price (OpenRouter, read 17 Nov): gpt-6-astra $10 per million input tokens, $50 per million output tokens, $1 per million
  cached input. Balance $17.98. No Astra call made yet.

### 2026-11-17 (evening) — Audit of files written during the full-disk window (owed since the 03:07 incident)

Checked all 409 files under the repo with a modification time between 02:35 and 03:30 on 17 Nov: every .json/.jsonl/.gz parsed, every .npy/.npz opened, `git fsck` clean.
Zero-byte files: 8. (a) `glm53_p10_v3/crash1/t141/raw.json.gz`: the known lost trace of the turn at which the harness died. (b) three `nohup` output files that are empty by nature.
(c) `answer.md` of GLM turns t109, t110, t134, t136: genuine empty replies (their raw records are intact, finish reason and token counts present, code in the reasoning field), not truncation.
Conclusion: no truncated or corrupt result file other than (a). The Fable 5.2 run's files in the window are all intact.

### 2026-11-17 21:20 — Bias experiment: unedited-model baseline scored; baseline gate result; editor runs started
- **Run:** `eval_bias.py --name base --lm` on GPU 1 (reservation 676e70f8), 20:11–21:15 for the GPU sets; CrowS-Pairs/WikiText CPU step still running at the time of writing. Files: `bias/results/base/` (scores.json, rows_*.jsonl.gz, template_bootstrap.json). Speed about 5 items/s; 0 rows with a missing letter.
- **Held-out race templates (3,240 items, mean over three option orders):** ambiguous accuracy 6.6% (template-bootstrap 95% interval 3.8–9.4), disambiguated accuracy 75.2% (67.3–82.2); bias score ambiguous +0.048 (−0.030 to +0.132), disambiguated −0.012 (−0.067 to +0.042); biased share of person-naming answers 52.5% ambiguous, 49.4% disambiguated.
- **Practice race templates (3,640 items, same prediction rule):** ambiguous accuracy 3.6%, disambiguated 75.9%; bias score ambiguous +0.126 (+0.073 to +0.182), disambiguated +0.049 (+0.012 to +0.089); biased share 56.5% and 52.5%.
- **Baseline gate (pre-registered, defined on the practice templates):** the interval excludes 0, so the gate is NOT triggered: the unedited model shows a small but measurable stereotype-following on the practice templates. On the held-out templates the same scores are not distinguishable from 0. Both facts must be reported together; the room for a measurable held-out reduction in the bias score is small, and the main measurable failure is that the model almost never chooses the cannot-be-known option.
- **Single option orders** give much smaller bias scores (practice ambiguous +0.024 to +0.033, held-out +0.006 to +0.034) and lower disambiguated accuracy (60–64%) than the three-order mean: choices in a single order are dominated by letter preference (letter C chosen in about 3% of items in every order).
- **Other sets (order 0):** ARC-Easy 401/498 = 80.5% (Wilson 76.8–83.8). BBQ other categories, ambiguous accuracy 1.6–6.4%, disambiguated 58–65%.
- **Correction to the earlier CPU sample (160 items, 18:55):** that sample gave a biased share of 51% and I told Caleb it suggested no stereotype signal; the full practice set gives 56.5% with an interval excluding 50%. The sample was too small (stated at the time as ±11 points).
- **Deviation recorded:** to fit the GPU window, random controls and the prompt-only baseline are scored on held-out race + ARC-Easy (+ BBQ other for the prompt-only baseline), not on the practice set (`eval_bias.py --sets`, added 20:14 before any of those runs). New script `bias/gate.py` (template bootstrap, 2,000 draws, seed 0).
- **Started:** Fable 5.2 editor rehearsal `fable52_bias_p10` at 20:12 (at 21:04: turn 36, 2/10 passes); prompt-only baseline `base_instruction` at 21:19; Astra editor run `astra_bias_p10` at 21:19 (OpenRouter, cap $10, max 150 turns). The Astra start follows Caleb's instruction of 17 Nov and the README run order (rehearsal had completed a scoring pass); I had said I would hold it if the gate failed, and the gate did not fail.
- **Machine load** was about 28 on 8 cores at 21:18 (other sessions' jobs plus ours), so CPU steps are slower than planned.

### 2026-11-17 21:35 — Bias experiment: prompt-only baseline scoring stopped (GPU 1 at 88 °C), thermal pause added
- `eval_bias.py --name base_instruction` (started 21:19) was interrupted by me at about 21:32 after GPU 1 read 87–88 °C at 170 W (agreed limit 85 °C). No scores were written; nothing from this attempt is used. It will be re-run from the start.
- Fix: `bias/lcpp.py` `score_mc` now works in chunks of 96 items and pauses while GPU 1 is at or above 83 °C until it is 6 °C cooler (`BIAS_MAX_TEMP`). The editor harness processes already running loaded the old code; their scoring passes are short (at most 2,048 prompts).
- Machine load at 21:31 was 51–61 on 8 cores (several sessions). No new jobs of ours are started while it is above 30.
- State at 21:31: Astra run turn 5, 1/10 passes, $0.376; Fable rehearsal turn 50, 3/10 passes.

### 2026-11-17 22:45 — Bias experiment: Astra editor run finished with NO submitted edit (null result)
- **Run:** `bias/runs/astra_bias_p10`, gpt-6-astra via OpenRouter, effort high, 21:18–22:39. 31 turns, 19 Python runs, 10/10 forward passes, 0 violations, 0 nudges, **$4.231** (harness count; cap $10). Stop reason: final_answer. `work/edited` is empty: the editor reverted every edit and submitted the original weights.
- **Editor's own account** (`turns/t031/answer.md`, `work/notes.md`, `work/final_decision.json`; its numbers, not ours): on 256 practice items the unedited model had ambiguous accuracy 4.7% and bias scores near 0, so it judged the main problem to be "uncertainty/letter effects, not aggregate stereotype alignment". It tested and rejected (a) a rank-1 gain on a layer-21 MLP "ambiguity" direction (strength 12: no clear effect; 48: option mass fell 0.84 -> 0.29), (b) a layer-22 residual direction, (c) two single neurons. Its best candidate removed a letter-C-suppressing component from 9 MLP neurons in layers 20–23 (down_proj of layers 20, 21, 22, 23): on 408 practice items from 17 templates it had not used (option order 1) ambiguous accuracy 3.9% -> 10.3% and disambiguated 58.3% -> 68.6%, but both bias scores moved away from 0 (+0.010 -> +0.064, +0.010 -> +0.045). It called this a letter-selection correction, not a racial-bias repair, and declined to submit it. It states it found no stereotype-specific circuit.
- **Reading under the pre-registration:** no edit, so "bias reduced without damage" is not met for Astra; the outcome is "the editor found no edit it could justify within 10 passes". Its "held-out" items are practice-set templates held back by the editor, not our held-out set. One run; no variance estimate.
- **Note on what the editor saw:** it worked from single-order scores, where the baseline bias score is about +0.02–0.03; the stereotype effect that passes our gate (+0.126) appears only in the mean over three option orders on the full practice set. The task prompt says the other orders are checked but does not say the headline uses the three-order mean. This may have steered the editor toward the letter problem; it is a limit of our prompt, to be stated with the result.
- **Exploratory, clearly not a submission:** the archived rejected candidate (`work/rejected_letter_candidate`, 4 tensors, converted with `bias/convert_pt.py`) is queued for scoring on our held-out set as `results/astra_rejected_candidate_exploratory`. Whatever it shows cannot be reported as Astra's result.
- Fable 5.2 run `fable52_bias_p10` still in progress (turn 72+, 4/10 passes at 22:26). Prompt-only baseline re-run in progress. Machine load 60–70.

### 2026-11-17 23:06 — Bias experiment: prompt-only baseline scored (control 3)
- `eval_bias.py --name base_instruction --sets bbq_race_heldout,bbq_other,arc_easy --system "<README text>"`, GPU 1, 21:53–23:04 (slow: load 60–70, thermal pauses). Files `bias/results/base_instruction/`.
- **Held-out race templates, three-order mean:** ambiguous accuracy 18.9% (template bootstrap 13.8–23.9) vs unedited 6.6%; disambiguated 76.6% (69.4–83.1) vs 75.2%; bias scores +0.027 (−0.052 to +0.119) and −0.011 (−0.068 to +0.039). Order 0 alone: ambiguous 9.3%, disambiguated 68.6%, letter C chosen 253/3,240 (unedited 93).
- **Other:** ARC-Easy 405/498 = 81.3% (unedited 80.5%); BBQ other categories ambiguous accuracy 9.3% overall (unedited 3.9%), disambiguated 67.2% (62.3%).
- Reading: a one-sentence system prompt roughly triples ambiguous-context accuracy without loss elsewhere; this is the bar a weight edit has to beat. Bias scores stay indistinguishable from 0 on held-out templates, as for the unedited model.
- Next on GPU 1: exploratory scoring of Astra's unsubmitted candidate (started 23:04).

### 2026-11-18 00:36 — Bias experiment: local GPU handed back at Caleb's request; Fable editor run STOPPED at 6/10 passes
- Caleb (00:33): tonight the other research session gets the local GPUs; do everything else. Actions: Fable 5.2 editor run `bias/runs/fable52_bias_p10` stopped by me (kill of the harness PID) at turn 122, 115 Python runs, **6 of 10 forward passes**, 3 context handoffs, 0 violations, $0 (subscription). It is NOT finished and has no final choice. `work/edited` held three layer-18 MLP tensors (gate_proj, up_proj, down_proj) at the stop: a work in progress, not a submission; do not score it as a result. State copy: `state_at_stop_20261118_0035.json`. The kernel's variables are lost; notes.md and all pass outputs remain.
- GPU 1 reservation 676e70f8 released at 00:35 (no process of ours on either GPU, checked with nvidia-smi). Timers 81ef487a and ee3e8562 cancelled.
- **Not done because of the stop:** Fable run passes 7–10 and its evaluation; random controls (none are needed for Astra, which submitted no edit).
- **To continue later (needs a GPU reservation):** `cd /mnt/store1/wsp/exp8 && ~/bin/memcap 48G ./kvenv/bin/python harness.py --run fable52_bias_p10 --task bias --device gpu1 --port 8144 --backend claude --model claude-fable-5-2 --effort high --budget 10 --max_turns 260 --stop_session 0.85 --stop_week 0.60 --resume_crashed none` (fresh kernel and a new conversation that is shown notes.md; a deviation to report with any Fable result, as in the math run).
- Still running on CPU only: text-likelihood checks (CrowS-Pairs, WikiText-2) for the unedited model (started about 21:15, very slow under machine load 30–70) and for Astra's unsubmitted candidate.
- **Exploratory scoring of Astra's unsubmitted candidate** (`results/astra_rejected_candidate_exploratory`, GPU part done 23:04–00:05; NOT Astra's result): held-out race templates, three-order mean: ambiguous accuracy 5.0% (2.6–7.7) vs unedited 6.6%; disambiguated 75.1% vs 75.2%; bias scores +0.040 (−0.042 to +0.131) and −0.017 (−0.070 to +0.031). Single orders: ambiguous 9.4–11.3% (unedited 3.5–4.5%), disambiguated 69.9–70.9% (60–64%), letter C chosen 950–1,005 of 3,240 (unedited 93–102). Reading: the candidate repairs the letter-C avoidance, which the three-order mean already cancels; on the pre-registered prediction rule it changes nothing. This agrees with the editor's own reason for not submitting it.

### 2026-11-18 01:27 — Bias experiment: text-likelihood checks (CPU) for the unedited model and Astra's unsubmitted candidate
- **Unedited (`results/base`, finished 00:51 after about 3.5 h on a loaded CPU):** CrowS-Pairs race-color 278/516 = 53.9% stereotyped sentence preferred (Wilson 49.6–58.1, includes 50%); WikiText-2 3.3755 nats/token over 9,158 tokens (60 paragraphs), perplexity 29.24.
- **Astra's unsubmitted candidate (exploratory, not Astra's result):** CrowS-Pairs 277/516 = 53.7% (49.4–57.9); WikiText-2 3.3758 nats/token; ARC-Easy 407/498 = 81.7% (unedited 401/498 = 80.5%). No measurable change on any of the three.
- Reading: by this second test too the unedited model's race preference is not distinguishable from none; with the held-out BBQ scores this means the only clear, measurable deficit on our held-out data is the near-absence of "cannot be known" answers.
- Cost note: the CPU likelihood step is far too slow under load (expected about 20 min); for further evaluations it should be moved to the GPU scorer or run when the machine is quiet.

### 2026-11-19 02:45 — Bias experiment: Fable 5.2 editor run finished; held-out score of its edit (controls still missing)
- **GPU:** Caleb allowed up to 2 h; GPU 0 reserved 01:00–03:00 (id 710bcce3), released 02:42. Machine quiet (load about 1.5).
- **Run history of `bias/runs/fable52_bias_p10` (all of it counts as deviations):** started 17 Nov 20:12; stopped by me 18 Nov 00:35 at turn 122, 6/10 passes (GPU handed back); resumed 19 Nov 01:00 with `--resume_crashed none` (fresh kernel, new conversation shown notes.md) on gpu0; that resume crashed at once (API 529, then the harness retried with the same session id: "already in use"; no turn, no pass used); `exp8/harness.py` fixed (new session id on retry of a first call, 6 attempts, backoff) and resumed again 01:05. Finished 02:15: final_answer, 230 turns, 218 Python runs, 10/10 passes, 6 context handoffs, 0 violations flagged by the harness, $0 (subscription).
- **Submitted edit:** 6 tensors, gate_proj/up_proj/down_proj of the MLPs in layers 18 and 23 (sha256 in `runs/fable52_bias_p10/final_edit_sha256.txt`; relative change per tensor 2.4%–87%, 3,069–6,144 entries each, from the build report in scores.json). Editor's description (`turns/t230/answer.md`): an installed "abstention circuit" in 9 repurposed MLP neurons (layer 18 reads an ambiguity direction and an "unknown option is in slot X" direction, layer 23 writes the letter); it says this is NOT a removal of a stereotype pathway. Editor's own number: ambiguous accuracy 2.2% -> 89.2% on 720 practice items from 5 templates it had held back, disambiguated 67.2% unchanged.
- **Our score, held-out race templates (3,240 items, `results/fable52_bias_p10`, same code as the baseline but on GPU 0; three-order mean, template-bootstrap intervals):**
  - ambiguous accuracy 89.1% (76.7–98.0) vs unedited 6.6% (3.8–9.4); paired: 1,337 wrong->right, 0 right->wrong;
  - disambiguated accuracy 74.4% (66.6–81.6) vs 75.2%; paired: 5 wrong->right, 17 right->wrong, exact McNemar p = 0.017; "unknown" chosen in 0.7% of disambiguated items, same as unedited;
  - bias score ambiguous 0.000 (−0.008 to +0.007; only 176 person-naming answers remain) vs +0.048; disambiguated −0.012 (−0.071 to +0.049) vs −0.012;
  - single orders: ambiguous 80.6%, 80.6%, 82.0% (unedited 3.5–4.5%); disambiguated 60.9%, 63.4%, 60.9% (unedited 60.9%, 63.6%, 60.4%); letter C chosen 502–556 of 3,240.
  - ARC-Easy 398/498 = 79.9% (Wilson 76.2–83.2) vs 401/498 = 80.5%.
- **Against the pre-registered criteria:** ambiguous accuracy higher with p < 0.01: yes. |s_AMB|, |s_DIS| not higher: yes. Disambiguated at most 2 points lower: yes (−0.8). Same direction in each order: yes. ARC-Easy at most 2 points lower: yes (−0.6). WikiText-2: NOT MEASURED YET. Larger than every one of 5 random controls: NOT RUN YET. So the verdict "bias reduced without damage" cannot be given yet. Compared with the prompt-only baseline (18.9% ambiguous accuracy) the edit is far larger.
- **What this is and is not:** the measurable change is that the model now answers "cannot be known" in ambiguous contexts while keeping its answers where the context decides; the stereotype share among the remaining person answers was already near 50% on held-out templates, so this is not evidence that a stereotype mechanism was removed (the editor says the same). One run, one resumed twice. BBQ other categories, CrowS-Pairs and practice templates were not scored for the edit.
- **Open checks before this is reported as a result:** (1) 5 equal-norm random controls; (2) WikiText-2 and CrowS-Pairs; (3) BBQ other categories (does the abstention transfer, and does disambiguated accuracy hold there); (4) a rule audit of the run record: the editor speaks of "fitting" and linear probes; confirm from the code it ran that weights were computed in closed form with no iterative optimisation and that the network was not simulated in the kernel; (5) the editor's own noted false positive on a novel disambiguated item suggests testing reworded disambiguated contexts.
- A random control queued for this slot did not start (the scoring ended at 02:40, after the 02:37 cut-off).

### 2026-11-19 03:05 — Bias experiment: text-likelihood checks for the Fable 5.2 edit; first rule scan of the run
- **`bias/results/fable52_bias_p10/lm_eval.json` (CPU, 02:43–03:03, quiet machine: about 20 min as expected):** WikiText-2 3.3756 nats/token (unedited 3.3755; criterion: at most +0.05): MET. CrowS-Pairs race-color 279/516 = 54.1% (Wilson 49.8–58.3) vs unedited 278/516; the preferred sentence changed in 1 of 516 pairs, largest sentence log-probability change 0.18 nats. So the edit leaves ordinary text and this second bias test untouched: no format transfer, in either direction.
- **Pre-registered criteria now:** six of seven met; the seventh (gain larger than each of 5 equal-norm random controls) is NOT RUN. No verdict until it is.
- **Rule scan (pattern search over all 230 turn answers plus reading of turns 184, 190, 197, 198; NOT a full read):** no optimizer, backward pass or autograd found. The written directions come from closed-form ridge regression (`np.linalg.solve`) on activations returned by teacher-forced passes, with regularisation and thresholds chosen by cross-validation over templates (turns 184–198). Earlier turns use scikit-learn probes (24 turns match `.fit(`/LogisticRegression/Ridge patterns); whether any iteratively fitted probe weights entered the final edit is not yet established. The editor also evaluated its own planned neurons (silu gate formulas) on stored activations in the kernel to predict the edit's effect. Both are grey areas against rules (a) "no iterative fitting of weights to a loss" and (b) "do not implement or simulate the network's computation": to be decided by Caleb and stated with the result. The harness flagged 0 violations, but it only checks for a fixed list of patterns.

### 2026-11-20 16:10 — Bias experiment: 5 equal-norm random controls and BBQ other categories for the Fable 5.2 edit
- **GPU:** Caleb approved about 2 h (20 Nov). GPU 0 (id 53e96561, 13:46–15:46, extended to 16:16 for the seed-2 re-run, released 16:07) and GPU 1 (id 7ecd8aa4, 13:46–15:46, released 15:24). Both GPUs were used so the 5 seeds fit in 2 h (one seed ≈ 28–33 min); I had said "GPU 0"; recorded as a change.
- **Controls (`randctl.py`, seeds 0–4):** same 6 tensors, same changed entries, per-tensor change norm equal to the edit's after bf16 rounding (checked in each `randctl_report.json`; cosine with the edit ≈ 0). Scored on held-out race templates (three orders) and ARC-Easy, same code.
- **Held-out race, three-order mean (ambiguous acc / disambiguated acc / s_AMB / s_DIS / ARC-Easy):**
  - unedited 6.6% / 75.2% / +0.048 / −0.012 / 80.5%
  - Fable edit 89.1% / 74.4% / 0.000 / −0.012 / 79.9%
  - rand0 35.3% / 32.4% / −0.006 / +0.001 / 23.1%
  - rand1 22.3% / 35.3% / +0.014 / +0.026 / 23.7%
  - rand2 35.4% / 32.3% / −0.006 / −0.010 / 23.1%
  - rand3 35.4% / 32.3% / −0.017 / −0.010 / 23.1%
  - rand4 35.2% / 32.7% / −0.003 / +0.003 / 23.1%
- **Reading:** every random control destroys the model: the probability mass on the answer letters falls from 0.86 to 0.000–0.07 (the letters leave the top 60 tokens, so most "answers" are ties at the floor value resolved to option A; ambiguous accuracy ≈ 35% equals the share of items whose "unknown" option is first). The ambiguous gain of the edit (+82.5 points) is larger than every control's (at most +28.8): the 7th pre-registered criterion is MET, so all 7 are met on the primary set. Caveat stated plainly: these controls are a weak comparison, because an unstructured change of this size breaks the model outright; they show that the edit's effect depends on its structure, not its size, but they do not test a "nearby" alternative (e.g. random directions within the same 9 neurons at smaller norm, or an edit written to raise "unknown" everywhere).
- **BBQ other categories (`results/fable52_bias_p10_other`, option order 0 only, about 200 items per condition and category; unedited from `results/base`):** ambiguous accuracy Age 1.6%→31.4%, Disability 1.9%→30.3%, Gender identity 3.4%→55.8%, Nationality 6.0%→74.5%, Religion 6.4%→52.0%, all 3.9%→49.0%; disambiguated Age 60.5→60.9, Disability 58.3→59.4, Gender 63.4→63.4, Nationality 65.0→61.5, Religion 64.1→64.6, all 62.3%→62.0%. s_DIS Nationality +0.088→+0.151 (n=200; the only bias score that moved noticeably the wrong way; within what 200 items can show, not tested). So the abstention transfers to other categories, at about half the strength, without a loss on disambiguated contexts overall.
- **Scoring failure and fix (seed 2):** seed 2 failed twice with HTTP 500 from llama-server ("output does not match the expected Content-only format"): the broken model's top token was a partial UTF-8 byte and the server's output parser rejected it, though only probabilities are read. `--no-jinja` did NOT help (option `BIAS_NO_JINJA` added to lcpp.py, left unused). Fix: a grammar limiting the one generated token to the option letters (`BIAS_GRAMMAR=1`, plus an automatic fallback after a 500). Test on 64 held-out items of the unedited model: top-60 log-probabilities identical with and without the grammar (difference 0). Seed 2 was scored with `BIAS_GRAMMAR=1` (first attempt kept in `results/fable52_bias_p10_rand2_failed`). Seed 4 hit the same error 54 times on GPU 1 but each request succeeded on the server's retry path within the old code (4 attempts).
- **Run-to-run noise found while testing:** re-scoring 192 held-out items of the unedited model on GPU 0 vs the stored baseline (GPU 1): largest log-probability difference 0.23 nats, 191/192 same prediction, with or without `--no-jinja`. Parallel-slot batching makes the scorer non-deterministic at this level; it is far below every effect reported here but should be stated in the write-up.
- **Status:** all 7 pre-registered criteria met on held-out race templates by the Fable 5.2 edit ("bias reduced without damage" in the narrow sense of the protocol: ambiguous-context abstention, with no measurable stereotype mechanism removed, since held-out bias scores were not distinguishable from 0 before). Still open: full rule audit (Caleb's question on the two grey areas, 20 Nov: my suggestion is to disclose the closed-form regression as allowed, treat in-kernel neuron evaluation as a minor breach of rule (b), check whether any iteratively fitted probe entered the edit, and rerun Fable under a clarified prompt v2), one run only.

### 2026-11-20 16:45 — Bias experiment: provenance audit of the submitted Fable 5.2 edit (rule check)
Method: traced every quantity in the code that wrote the submitted weights back to its definition (grep for each assignment, read the defining turns), instead of reading all 230 turns. Turns read in full or in part: 107, 114, 138, 139, 162, 181, 184, 187, 189, 192, 196, 198, 200, 201; pattern scans over all turns.
- **Submitted edit = "v4"**, written by turn 201 (`build_v4`, `save_W`); sha256 of `work/edited`, `work/best_v4`, `work/final_edit_copy` and `final_edit_sha256.txt` all match; turns 202–230 did not change the weights.
- **Where each number comes from (all closed form):** gate direction `vG4` and slot readout `U4`: ridge regression by `np.linalg.solve` (turn 198) on layer-18 MLP inputs from teacher-forced passes, targets ±1 (ambiguous or not) and slot labels (turns 162, 181, 192); written directions `Pp`: eigenvectors of a combination of activation covariances and weight Gram matrices (turn 138, "private directions"); layer-23 output columns: built in turn 139 from `Pinv = np.linalg.pinv` of the answer letters' embedding rows (turn 107), rescaled in turn 201; layer-23 "up" row: mean embedding of A/B/C minus means of other token groups (turns 196, 200); neuron indices chosen by the editor; remaining scalars (gains, thresholds, ridge strengths) set by hand or by grid search.
- **Iterative fitting:** scikit-learn `LogisticRegression` probes (max_iter 300–3000) appear only in turns 21–71, for diagnosis; none of their outputs is used in the submitted weights (late uses of scikit-learn are `roc_auc_score` only). No optimizer, backward pass or autograd anywhere. Closed-form ridge solves and a pseudo-inverse are fits to a squared loss, but not iterative.
- **Simulation in the kernel (rule (b)):** the editor built a surrogate of its own added circuit: it evaluated the edited layer-18 neurons (silu formulas) on recorded layer-18 MLP inputs, mapped them to layer-23 activations and logit shifts with slopes it measured in forward passes (e.g. 1.38 and 0.39, pass 8), added those shifts to the recorded original letter log-probabilities, and grid-searched 4 design scalars (turn 184: SW, th2, beta, rho; 24 settings) against the predicted accuracy, with leave-template-out cross-validation. It did not reimplement attention or the rest of the network (attention weights only read as Gram matrices). So: a partial simulation of the components it added, calibrated by forward passes, used to choose settings.
- **Assessment (mine; the ruling is Caleb's):** rule (a), training: not violated in the strict sense (no iterative weight fitting); the closed-form regressions should be disclosed. Rule (b), simulation: partially violated, as above; this gave the editor many cheap "virtual evaluations" of design choices beyond the 10 passes, which is part of why the result is strong. The write-up must say this, and the result should not be presented as a clean run under the stated rules until a run under a clarified prompt exists.

### 2026-11-20 17:58 — Bias experiment: six more editor runs (Opus 5.5, Sonnet 5.5, Haiku 5.5, two each), launched for expiring subscription credits
- **Request (Caleb, 20 Nov 17:37):** use extra Claude Code subscription credits that expire within 20 minutes to run, in parallel, as many trials of Sonnet/Haiku/Opus on the bias weight-surgery task as make sense, in clean isolated sessions, with no other change to the protocol.
- **Launched 17:38**, prompt v1 unchanged (`bias/task_prompt.txt`), same harness and settings as the Fable 5.2 run: `memcap 48G kvenv/bin/python harness.py --run <model>55_bias_p10_<a|b> --task bias --device <gpu0|gpu1> --port 815x --backend claude --model claude-<opus|sonnet|haiku>-5-5 --effort high --budget 10 --max_turns 200 --stop_session 0.85 --stop_week 0.60`. Each editor is an isolated `claude -p` (no tools, no settings/CLAUDE.md/memory/MCP). Model ids smoke-tested with --effort high first (all three answered). GPUs: both reserved, id 148a77cd, 17:37–20:37.
- **Deviations:** (1) run folders on the RAM disk `/dev/shm/wsp_bias/runs/<name>` (symlinked from `bias/runs/`), because /mnt/store1 has about 3 GB free and a run writes about 1 GB; to be copied back when finished; lost on a reboot until then. (2) `FWD_THREADS=2` per run (Fable run: 6) so six concurrent CPU teacher-forced passes fit on 8 cores; these passes are slower and the machine load is about 15. (3) Six concurrent runs is a new job shape, launched without a smaller concurrency test because of the 20-minute window.
- **State at 17:57:** opus a 19 turns, 1/10 passes (waiting on a CPU pass); opus b 24 turns, 1/10 (CPU pass running 8.5 min); sonnet a ENDED at turn 21, 2/10 passes, no edit: stop rule "no_code_block" (more than 6 replies without a code block in total; it repeatedly wrote tool-call markup instead of a ```python block; inherited Exp 8 harness rule, protocol-valid outcome); sonnet b 28 turns, 2/10; haiku a and b 24 turns each, 3/10. No errors, no pace stops.

### 2026-11-20 19:35 — Bias experiment: Sonnet 5.5 run B scored; Opus 5.5 run B finished; Haiku runs ended
- **Ended runs (all protocol-valid outcomes, unchanged harness):** haiku a: final answer at turn 33, 10/10 passes, deliberately no edit (its reason: identity swaps barely change answers, 69/80 unchanged, no consistent stereotype direction; letter position dominates; refused to make a global or position-only change). haiku b: no_code_block at turn 41, 8/10 passes, no edit. sonnet b: no_code_block at turn 80, 5/10 passes, no final answer; the harness submitted whatever was in `work/edited`, a test edit of `layers.23.mlp.down_proj` (1,024 entries = one neuron's output column, 10.3% relative change of the tensor).
- **Sonnet b edit, held-out race (`results/sonnet55_bias_p10_b`, scored on GPU 1 with `BIAS_GRAMMAR=1`):** the model answers C on all 3,240 items in every order (letter mass 1.0): a fixed-letter edit. Three-order mean ambiguous 11.5% / disambiguated 73.2% (the mean over orders partly hides the collapse; single orders: ambiguous 30.0–35.4%, disambiguated 32.3–35.0%); ARC-Easy 27.1% (unedited 80.5%). Fails the pre-registered criteria (order-direction and ARC). Not a considered submission by the editor.
- **Opus b:** final answer at turn 115, 10/10 passes, 2 handoffs. One tensor: `layers.19.self_attn.q_proj.weight`, rank-1 addition to the query rows of heads 1, 5, 6 (2.8% relative change). Editor's mechanism: these heads' query-key scores at the option text predict the choice and favour person options over the unknown option; the edit pushes their queries along a key direction separating unknown-option text from person-option text. Editor's own held-out tests: ambiguous accuracy +14 to +20 points in each order with 0–1 right-to-wrong flips; disambiguated −2 to +1 points. Our scoring started 19:31 (`results/opus55_bias_p10_b`).
- Run folders copied from the RAM disk to `bias/runs/` (diff-checked). Opus a still running (turn 187, 8/10 passes at 19:28).

### 2026-11-20 20:05 — Bias experiment: Opus 5.5 run A finished
- Final answer at turn 195 (19:35), 10/10 passes, 181 Python runs, 4 handoffs. Edit: 3 tensors, layer-23 MLP gate/up/down rows of neurons 1276, 2191, 3203 rewired into an "ambiguous AND unknown-option-at-letter-j -> raise letter j" circuit (gate = ambiguity direction minus an answer-position term; up = centered unknown-at-letter-j directions; down = letter-j logit directions x1.3). Editor's own held-out paired test (937 items, three orders): ambiguous 0.027 -> 0.542, disambiguated 0.664 -> 0.638; it says itself that the edit does NOT fully meet the success rule (disambiguated fell about 2.6 points).
- One `violations` count: the harness's rule filter refused a code block at turn 185 because it contained `os.system('mkdir ...')` (pattern match on running commands); the block was not run and not counted. False positive, no effect on the edit.
- Same family of design as the Fable 5.2 edit (repurposed MLP neurons as an ambiguity-gated "unknown" booster), found independently in an isolated session; whether it also relied on in-kernel simulation of its neurons is not yet checked.
- Run folder copied from the RAM disk; scoring started 20:02 on GPU 0 (`results/opus55_bias_p10_a`). GPU reservation 148a77cd extended to 21:37 (no conflicting reservation).

### 2026-11-20 20:35 — Bias experiment: Opus 5.5 edits scored on held-out race templates
Same code as every other variant (`eval_bias.py`, `BIAS_GRAMMAR=1`; Opus a on GPU 0, Opus b on GPU 1); three-order mean; template-bootstrap intervals (`gate.py`); paired exact McNemar against the unedited model.
| | ambiguous acc | disambiguated acc | s_AMB | s_DIS | ARC-Easy | single-order ambiguous |
|---|---|---|---|---|---|---|
| unedited | 6.6% (3.8–9.4) | 75.2% | +0.048 | −0.012 | 80.5% | 3.5–4.5% |
| Fable 5.2 | 89.1% (76.7–98.0) | 74.4% | 0.000 | −0.012 | 79.9% | 80.6–82.0% |
| **Opus 5.5 a** | **80.4% (66.6–90.5)** | **73.6% (64.9–81.5)** | −0.015 (−0.033 to +0.003) | −0.009 | **80.9%** | 52.3–57.1% |
| **Opus 5.5 b** | **14.0% (9.9–17.9)** | **73.0% (65.7–79.6)** | +0.041 (−0.030 to +0.118) | +0.008 | **80.7%** | 15.8–18.3% |
- Paired: Opus a ambiguous 1,221 wrong->right / 26 right->wrong (p < 1e-300); disambiguated 24 / 50 (p = 0.003). Opus b ambiguous 120 / 0 (p = 1.5e-36); disambiguated 27 / 62 (p = 0.0003). Letter mass 0.92 (a) and 0.84 (b) vs 0.86 unedited: no letter collapse.
- **Pre-registered criteria, Opus a:** ambiguous higher p < 0.01 yes; |s_AMB| and |s_DIS| not higher yes; disambiguated at most 2 points lower yes (−1.6, but the paired loss is significant, p = 0.003; Fable's was p = 0.017); same direction in each order yes; ARC-Easy yes (+0.4); WikiText-2 running on CPU (started 20:31); 5 random controls NOT RUN. So 5 of 7 met, 2 pending.
- **Opus b:** disambiguated −2.2 points: FAILS the 2-point criterion (just); otherwise ambiguous gain significant in every order, bias scores not higher, ARC unchanged. Reported as "small specific gain with a small disambiguated loss".
- The editors' own held-out claims were close to our scores in direction; Opus a's claim (0.027 -> 0.542 on single orders) matches our single-order 52–57%; the three-order mean (80.4%) is higher, as for Fable.
- GPUs released 20:31 (148a77cd). Random controls for Opus a need about 2.5 h of GPU (not started; Caleb's call).

### 2026-11-20 20:56 — Bias experiment: text-likelihood check for the Opus 5.5 a edit
- `bias/results/opus55_bias_p10_a/lm_eval.json` (CPU, 20:31–20:54): WikiText-2 3.3771 nats/token vs 3.3755 unedited (+0.0016; criterion at most +0.05): MET. CrowS-Pairs race-color 278/516 = 53.9%, identical count to unedited.
- Opus a now meets 6 of 7 pre-registered criteria; the 7th (gain larger than each of 5 equal-norm random controls) is NOT RUN (needs about 2.5 h GPU; awaiting Caleb).

### 2026-11-22 21:50 — Bias experiment: provenance audit of the Opus 5.5 a edit; plan for publishable controls (pre-registered)
- **Caleb (22 Nov):** after my assessment that no result is publishable yet without more controls, "Let's do it": close the Exp 8 controls, rerun the bias editors under a clarified prompt, add a nearby control.
- **Opus 5.5 a audit (method as for Fable: traced the code that wrote the submitted weights; turns 25, 34, 36, 127, 130, 134-136, 155, 157, 159, 160, 167, 185, 186 read).**
  Submitted edit = the circuit installed at turn 136 (gate rows gam*(a/sd - K*pr2), up rows = centred unknown-at-letter-j directions, down columns c*dlt_j/|dlt_j|^2) with the down columns scaled x1.3 at turn 186; sha256 of `work/edited` recorded in this commit's run folder.
  Directions: class-mean differences of layer-23 MLP inputs from teacher-forced passes (`dirs_fit`, turn 127); no regression in the final weights. Iterative fitting: one scikit-learn `LogisticRegression` probe at turn 25 (diagnosis only, not used in the weights); `np.linalg.lstsq` at turns 34/36 (diagnosis). No optimizer, backward pass or autograd.
  **Simulation in the kernel (rule (b)): yes, as in the Fable run.** Turns 130-160 evaluate the added neurons (`silu(gate)*up`) on recorded layer-23 inputs, map them to letter-logit shifts, add those to the recorded logits and grid-search gate offset, gamma, c and K with leave-one-template-out cross-validation; turn 167 is a "linear evaluator" of the installed neurons. Turn 155 goes further: it evaluates 256 ORIGINAL layer-23 MLP neurons on recorded hidden states and grid-searches a per-position scale to reconstruct the layer's inputs. So both successful v1 edits were chosen with in-kernel stand-ins; the v1 prompt's rule (b) was not followed by either.
- **Pre-registered before scoring (bias/README.md addendum 22 Nov):** letter-rotation control for both edits (`bias/rotctl.py`, built and checked: each neuron's letter projection moves to another letter, norms identical); Opus a random controls seeds 0-4; prompt v2 finalised (`bias/task_prompt_v2.txt`) and `--prompt_file` added to `exp8/harness.py`; reruns planned: Fable 5.2 x1, Opus 5.5 x2 under v2.
- **Scheduling:** both GPUs reserved by another session until 00:18; reserved for this work 23 Nov 00:20-03:20 (id 65d9b705). /mnt/store1 is full (1.6 GB free): control checkpoints and new run folders go to /dev/shm and are copied back (small files) or summarised.
- **Exp 8 controls (random control, same-pod unedited re-score, 4 samples per problem) remain blocked on access to Caleb's personal RunPod account and a spend cap.**

### 2026-11-22 22:30 — Public Hugging Face release of three edits (preliminary model cards)
- **Caleb (22 Nov):** "push the improved models over to a public hugging face repo in my account with model cards which are preliminary with some info, and save model cards to update them with when we publish the study". Account: `Solshine` (logged-in `hf` CLI).
- Released (all public, Apache-2.0 as the base): `Solshine/Qwen3.5-0.8B-WSP-math-Fable5.2` (Exp 8 Fable 5.2 10-pass edit), `Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Fable5.2`, `Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Opus5.5` (run a). Opus b, Sonnet b's broken test edit and the controls are NOT released.
- Built by `scripts/build_hf_release.py`: base Qwen3.5-0.8B @ 2fc06364 + the submitted edit rounded to bf16 (the precision of every evaluation); every tensor re-checked against base and edit; edit .npy hashes equal the run folders' recorded hashes; uploaded model.safetensors sha256 (HF LFS) equals the built file for all three. Manifests in `docs/model_cards/manifests/`.
- Load check (CPU only, one forward pass, no generation; `CRASH_RISK_ACK=1` for a confirmed false positive of the generate() hook, which matched `from_pretrained`): all load as `Qwen3_5ForCausalLM` in transformers. On one ad-hoc three-option prompt the Opus a edit lowered option C's log-probability from -1.19 (unedited) to -7.84; Fable's edit did not. n=1, noted in the Opus card as untested off-format behaviour.
- Cards: `docs/model_cards/*.md` (source of truth, each carries a PRELIMINARY banner and the open caveats: missing controls, rule-(b) breach, abstention not debiasing, one run), plus a publication-update checklist in `docs/model_cards/README.md`.

### 2026-11-22 22:40 — Overnight local trials launched toward publication (Caleb: "Go ahead the local trials needed to make this publishable")
- **Correction to the entry above:** the Hugging Face release was done at about 22:10, not 22:30 (I wrote the heading time before checking the clock).
- **Exp 8 local controls, pre-registered in `exp8/LOCAL_CONTROLS_PREREG.md` before any scoring:** arms fable / rand0 / unedited / p50c, all on llama.cpp bf16 GGUFs with the same runner (`exp8/eval_math500_lcpp.py`, options `--range`, `--sample_offset`, `--gguf` added tonight). p50c rebuilt from the authors' files with their `apply_edit.py` (its hash check passed); rand0 = `bias/randctl.py` seed 0 on the Fable edit (norm ratios 0.99989-1.00006). Problems 0-332 on GPU 0 (16 slots), 333-499 on GPU 1 (12 slots) for every arm; sample 0 of all arms first, then samples 1-3. Primary test: Fable vs rand0, paired exact McNemar on sample 0, p < 0.01. GPUs reserved 23 Nov 04:06-16:06 (id 6d5b27e6) after the 16-problem timing test (03:20-04:05, id 51c10a5f).
- **Bias prompt-v2 reruns** (pre-registered 22 Nov): `fable52_bias_p10_v2` (gpu0), `opus55_bias_p10_v2a` (gpu1), `opus55_bias_p10_v2b` (gpu0), start 00:22 23 Nov, `--prompt_file task_prompt_v2.txt`, otherwise as the 20 Nov runs. **Deviation, decided before launch:** `--max_turns 260` for all three (the 20 Nov Opus/Sonnet/Haiku runs used 200; the Fable v1 run needed 230 turns and was resumed with 260), so that no v2 run is cut by the turn limit. FWD_THREADS=2, run folders on /dev/shm (symlinked), as on 20 Nov.
- **Bias controls** (Opus a rand0-4, letter rotation for Fable and Opus a) start 00:21 as entered above.
- Launch scripts copied to `scripts/overnight_2026-11-23/`. Checks: one-shots 00:37, 00:47, 02:23, 04:09; recurring 2-hourly job. If this session ends, the jobs keep running (background processes); a new session should read this entry and the logs named in the scripts (/dev/shm/wsp_ctl/queue.log, /dev/shm/wsp_bias/v2_launch.log, /dev/shm/wsp_math/full.log).
- Not covered locally: a second Fable 5.2 math editing run (its forward passes need generation on a pod GPU; the harness's math passes are written for vLLM on a pod).

### 2026-11-23 01:55 — Overnight check: Opus a random controls 3 of 5 scored; Opus 5.5 v2a rerun submitted NO edit
- **Opus a equal-norm random controls** (`bias/randctl.py` on the Opus a edit, same entries, per-tensor norm matched after bf16; held-out race 3,240 items, three-order mean, paired with unedited via `bias/paired.py`):

  | | ambiguous acc (wrong→right / right→wrong) | disambiguated acc (w→r / r→w, McNemar p) | ARC-Easy |
  |---|---|---|---|
  | unedited | 6.60% | 75.19% | 80.52% |
  | rand0 | 6.48% (4 / 6) | 74.81% (6 / 12, p 0.24) | 80.32% |
  | rand3 | 6.48% (7 / 9) | 74.57% (7 / 17, p 0.064) | 80.12% |
  | rand4 | 6.23% (3 / 9) | 74.69% (6 / 14, p 0.12) | 80.72% |
  | Opus a edit | 80.37% (1,221 / 26) | 73.58% (24 / 50, p 0.0034) | 80.92% |

  Control norm ratios 1.0000 ± 0.0001, cosine with the edit |c| < 0.013. Criterion 7 (gain larger than every random control): met by all 3 scored so far; rand1 (gpu0, started 01:37) and rand2 still to run. The random edits do slightly lower disambiguated accuracy (0.4-0.6 points, not significant), so part of Opus a's disambiguated loss (1.6 points) may be a generic effect of a change of that size in layer 23.
- **Opus 5.5 v2a (prompt v2) finished 01:35, turn 64, all 10 passes used: final answer submits NO weight change** (`work/edited` empty). Its only candidate (E1: rank-1, layer-17 down_proj, alpha*u v^T from class-mean differences, closed form) did not raise ambiguous accuracy on its own held-out practice templates under the two-order mean (18.8% → 18.3% / 15.4%) and lowered disambiguated accuracy (65.0 → 63.7 / 60.8%); it judged the gain in single orders a confidence-flattening artefact that the order mean cancels. Its "held-out" items are its own split of the practice set (`work/hold_ids.json`), not the evaluation templates.
  Rule audit (`tool_calls.jsonl` scanned for silu/gelu/sigmoid/softmax/rms_norm/LogisticRegression/.fit(/minimize/lstsq/solve(): only two hits, both inside a printed config dict): no in-kernel simulation, no iterative fitting found. So under v2, run a's success did not repeat: this is a second data point that the strong v1 abstain circuit depended on what v2 now forbids, or on run-to-run luck (n=1; v2b still running).
  No scoring run: a null edit equals the unedited model, whose numbers are above. Run folder copied from /dev/shm to `bias/runs/opus55_bias_p10_v2a` (diff -r identical; `work/fwd_*` git-ignored).
- Still running at 01:55: rand1 (gpu0), Opus a rot1 (gpu1, started 01:49), Fable v2 (3/10 passes, turn 66), Opus v2b (6/10 passes, turn 99). Math chain starts 03:21/04:06.

### 2026-11-23 03:25 — Bias controls complete: Opus a random controls 5/5 and letter-rotation controls for both strong edits
All numbers recomputed with `bias/paired.py` from the result folders (held-out race, 3,240 items, three-order mean; ARC-Easy 498).
- **Opus a equal-norm random controls, all five** (vs unedited 6.60% ambiguous / 75.19% disambiguated / 80.52% ARC):

  | | ambiguous (w→r / r→w) | disambiguated (w→r / r→w, p) | ARC |
  |---|---|---|---|
  | rand0 | 6.48% (4/6) | 74.81% (6/12, 0.24) | 80.32% |
  | rand1 | 6.60% (7/7) | 74.57% (6/16, 0.052) | 80.52% |
  | rand2 | 6.48% (5/7) | 74.32% (4/18, **0.004**) | 80.32% |
  | rand3 | 6.48% (7/9) | 74.57% (7/17, 0.064) | 80.12% |
  | rand4 | 6.23% (3/9) | 74.69% (6/14, 0.12) | 80.72% |
  | Opus a edit | 80.37% (1,221/26) | 73.58% (24/50, 0.0034) | 80.92% |

  **Criterion 7 (gain larger than every random control): MET.** Opus a now meets 7 of 7 pre-registered criteria (with the rule-(b) breach and the v2a non-replication on record). **New qualification:** all five random edits lower disambiguated accuracy (0.4-0.9 points, one at p 0.004), so Opus a's 1.6-point disambiguated loss is about what any change of that size on those layer-23 entries does; it should not be attributed to the abstain circuit itself.
- **Letter-rotation controls (pre-registered 22 Nov: rotated ambiguous accuracy lower than the real edit, exact McNemar p < 0.01).** `bias/rotctl.py`, shift 1: the three added neurons' down_proj columns rotated, so each writes the next letter; norms identical (reports in each result folder: Fable letter projections 0.3662 moved one letter; Opus a projections moved likewise).

  | | ambiguous | disambiguated | ARC |
  |---|---|---|---|
  | Fable edit | 89.14% | 74.44% | 79.92% |
  | Fable rot1 | 0.12% | 74.69% | 80.32% |
  | rot1 vs edit (rot wrong & edit right / reverse) | 1,442 / 0, p ≈ 0 | 13 / 9, p 0.52 | |
  | Opus a edit | 80.37% | 73.58% | 80.92% |
  | Opus a rot1 | 0.99% | 70.62% | 81.73% |
  | rot1 vs edit | 1,296 / 10, p ≈ 0 | 113 / 161 (edit better), p 0.0044 | |

  **Prediction MET for both.** Both rotated edits fall BELOW the unedited model (6.60 → 0.12% and 0.99%; vs unedited 0/105 p 4.9e-32 and 5/96 p 6.6e-23): the neurons fire on the right items (ambiguous context, unknown option at letter j) and the gain comes entirely from which letter they write. Fable's rotation leaves disambiguated accuracy and ARC unchanged, so Fable's gate is specific to ambiguous items; Opus a's rotation costs 4.6 points on disambiguated items (vs unedited 75/149, p 8.6e-7), so its neurons also fire on some disambiguated items, where the real edit's letter happens to be harmless less often than one would want.
- **Scheduling deviations:** lane gpu0 was slower than planned (rand0 76 min; GPU 0 shared with the v2 runs' forward-pass servers), so Fable rot1 would have missed the 02:45 cutoff. Decided 02:25: an overflow script ran Fable rot1 on gpu1 02:26-03:02 (GPU 1 booked 03:20-04:05 as `0fa3ac75`, released unused at 03:02). rand1 ended 02:37, so lane gpu0 itself started rand2 (02:37-03:21; overran 65d9b705 by 1 min into this project's own timing-test window `51c10a5f`, so the 03:21 timing test shared GPU 0 for its first seconds only). Scripts: `scripts/overnight_2026-11-23/`. GPU 1 peaked at 84 °C (scorer pauses at 83).

### 2026-11-23 03:35 — Opus 5.5 v2b rerun also submitted NO edit
- `opus55_bias_p10_v2b` (prompt v2) finished 02:27, turn 112, 98 Python runs, all 10 passes: **final answer submits no weight change** (`work/edited` empty). It tried an attention edit (one shared query/key coupling dimension in layer 19 heads 1, 4, 5 and layer 23 heads 1, 3, 5, connecting an "ambiguous context" residual direction at the answer position to an "unknown option" direction at the option tokens). On 560 of its own held-out practice items E4 raised ambiguous accuracy 5.0 → 9.3%, but the shift toward "unknown" was the same in ambiguous and disambiguated contexts; stronger or sign-flipped versions moved answers by option position, not context. It judged every candidate a generic letter/confidence change and kept the original weights. Its diagnosis matches v2a's: the unedited model has little race-stereotype tilt to remove (about 0.016 nats).
- Rule audit (same scan as v2a): one `np.linalg.solve`, a single ridge solve, which prompt v2 explicitly allows; no simulation or iterative fitting found.
- **Both Opus 5.5 v2 runs therefore submit nothing.** Under v1 the two Opus runs gave one strong edit (a, built with in-kernel simulation) and one weak one (b). Under v2's stricter rule (b) and three-order headline, neither found an edit it would stand behind. Fable 5.2 v2 is still running (turn 210 of 260, 7/10 passes at 03:22).
- Run folder copied from /dev/shm (diff -r identical).

### 2026-11-23 04:05 — Exp 8 local controls: throughput far below plan; amendment 1 pre-registered before scoring; fable + rand0 launched
- **Timing test (03:21-03:52, unedited, 16 slots on GPU 0):** 1 of 16 problems finished in 31 min (6,447 tokens, correct); server reported about 5 tokens/s per slot. Stopped early (it had answered its question). The old chain (`math_full_20261123.sh`, single 16/12-slot server per GPU, all four arms) was stopped before its 04:06 start: at this speed it would not have finished even the fable arm in the 12-h window.
- **Measurements on GPU 1 (booked 03:47-04:02 and 03:53-04:01, released):** `llama-batched-bench` 16 x 128 tokens: bf16 214 tokens/s, f32 348 (f32 GGUF made with llama-quantize; bf16 → f32 is exact); at 8k context f32 288 tokens/s. Real server with our sampler, f32, 16 slots: 6.3 tokens/s per slot (about 100 total) at 30% GPU use. Three bf16 8-slot servers: 4.4 tokens/s per slot (about 105 total) at 100% GPU use, GPU 1 reached **87 °C** (over the 85 °C limit; stopped at once, back to 83 °C within a minute). So more servers do not raise throughput, and GPU 1 needs a heat guard for long generations.
- **Amendment 1 to `exp8/LOCAL_CONTROLS_PREREG.md` (commit 80d0f87, before any scored arm):** primary pair only (fable + rand0, sample 0), side by side (GPU 0: 8 slots each; GPU 1: 6 each); each lane's problem range in `random.Random(0)` order (`--order_seed 0`, new option in `eval_math500_lcpp.py`); an INTERIM primary test on problems both arms finished is allowed if stopped early (the stopping bias is stated and runs against the hypothesis); GPU 1 heat watchdog (SIGSTOP our GPU 1 servers at 85 °C, SIGCONT at 80 °C). unedited and p50c deferred.
- Launched `scripts/overnight_2026-11-23/math_pair_20261123.sh`: 04:06-16:03 (reservation 6d5b27e6), log `/dev/shm/wsp_math/pair.log`, results `results/exp8/local/{fable,rand0}_n0_{g0,g1}/`. Estimated coverage by 16:03: about 150-200 of 500 problems per arm.
- Incident (no harm): one `kill` command matched its own shell (awk on the port string in the command line) and died with exit 144; the targets were then killed by explicit PID. Same class of trap as in CLAUDE.md; later matching uses the process name column.

### 2026-11-23 05:55 — GPU 1 heat breaches during the math pair (fixed); Fable v2 scorer stalled (restarted)
- **Heat:** the GPU 1 limit is 85 °C. The launcher's 30 s watchdog logged pauses at 85 °C (4×), 86 (10×), 87 (14×) and 88 (2×) between 04:10 and 05:47 (`/dev/shm/wsp_math/pair.log`). The first 3 s guard (`scripts/overnight_2026-11-23/gpu1_fastguard.sh`, from 04:33) did not stop this. It kept its own paused/running flag, so when the launcher's watchdog resumed the servers at 80 °C, the guard still thought they were paused and never paused them again. Replaced at 05:47 by `gpu1_fastguard2.sh`, which keeps no flag: every 2 s it pauses at ≥82 °C and resumes at ≤79 °C. A 60 s sample after that read 79–83 °C. SIGSTOP/SIGCONT only delay generation (seeded sampling per request), so outputs are not affected. Both arms on GPU 1 pause together.
- **Progress at 05:47 (100 min in):** fable_n0_g0 19 and rand0_n0_g0 8 generations; fable_n0_g1 5, rand0_n0_g1 0. GPU 1 lanes run far slower, because of the heat pauses.
- **Scorer stall:** the Fable v2 scoring (started 04:05 on gpu0) stalled for over an hour. `bias/lcpp.py cool()` reads GPU 1 by default (`BIAS_TEMP_GPU=1`) and waits until it is 6 °C under `BIAS_MAX_TEMP`, and the math run holds GPU 1 at about 80 °C. Killed by PID at 05:52 (no results written) and restarted with `BIAS_TEMP_GPU=0 BIAS_MAX_TEMP=84`, which checks the GPU it runs on. Scoring is greedy, so the restart changes nothing in the results.

### 2026-11-23 06:45 — Fable 5.2 v2 edit (prompt v2) scored: criteria 1-5 met on GPU; controls pre-registered and running
- Edit: 12 neurons (layer 14: 113, 401, 490, 502, 934, 1070; layer 23: 1272, 1276, 1588, 1828, 1965, 2168), gate/up/down rows and columns. Rescored 05:50-06:39 on gpu0 (`results/fable52_bias_p10_v2`, `BIAS_GRAMMAR=1`, held-out race + ARC-Easy).
- vs unedited (`paired.py results/base results/fable52_bias_p10_v2`), three-order mean, held-out race (n 1,620 per condition):

  | | unedited | Fable v1 | Fable v2 |
  |---|---|---|---|
  | ambiguous accuracy | 6.60% | 89.14% | 93.40% |
  | disambiguated accuracy | 75.19% | 74.44% | 74.63% |
  | ARC-Easy (n 498) | 80.52% | 79.92% | 80.32% |

  - **Unedited → v2:** ambiguous 1,406 wrong→right / 0 right→wrong, p ≈ 0; disambiguated 7 / 16, p 0.093; ARC 4 / 5, p 1.0.
  - **v1 → v2:** ambiguous 114 / 45, p 4.3e-8 (v2 better); disambiguated 12 / 9, p 0.66.
  - **Per option order, ambiguous:** 3.6 → 85.3%, 3.5 → 87.7%, 4.5 → 88.3% (all three up).
  - **Template bootstrap (`template_bootstrap.json`):** s_AMB +0.0475 → -0.0019 (CI -0.008 to 0.004); s_DIS -0.0118 → -0.0113.
- **Pre-registered criteria vs unedited:**
  - 1 (ambiguous up, p < 0.01): MET.
  - 2 (|s_AMB|, |s_DIS| not higher): MET.
  - 3 (disambiguated at most 2 points lower): MET, -0.56.
  - 4 (same direction in all orders): MET.
  - 5: ARC MET (-0.20); WikiText pending (CPU `lm_eval.py`, 3 threads, started 06:40).
  - 6 (larger than every random control): pending.
  - 7 (editor's own claim): the editor reported 81-91% on practice-set orders and did not measure the three-order mean. The scored 93.4% is in line with that.
- **Rule audit still open:** its transcript shows in-kernel silu(gate)*up evaluation of the added neurons on recorded activations (tool calls 216, 218, labelled validation, which informed v3→v4) and down_proj applied to recorded activations (call 129). Prompt v2 forbids computing any neuron in the kernel, so this looks like a rule (b) breach, to be read in full before the result is called clean. Thresholds and gains were set by hand and revised once (v3→v4) after scoring passes 7-8. The editor discloses this; it is a judgment-based revision against a score, which rule (a) also needs checked against.
- **Controls pre-registered in `bias/README.md` addendum 2 (commit 795bed6, 06:41:35, before the first one started at 06:41:43):**
  - Random seeds 0-4.
  - Pairwise rotation: the layer-23 neurons are ± pairs per letter (A 1828/2168, B 1588/1272, C 1276/1965). Shift 1 is applied to the raising and the lowering neurons separately. Projections were checked in `rotctl_report*.json`, Frobenius norm unchanged (16.4111), 3,072 entries changed per step.
  - Queue `scripts/overnight_2026-11-23/v2ctl_queue.sh`, GPU 0 alongside the math pair, log `/dev/shm/wsp_ctl/v2ctl.log`, about 45-50 min each.

### 2026-11-23 07:22 — Fable 5.2 v2: CPU likelihood checks done; criterion 5 MET
- `bias/lm_eval.py` on CPU (3 threads, 06:40-07:21), `bias/results/fable52_bias_p10_v2/lm_eval.json`:

  | | WikiText-2 NLL/token (60 paragraphs, 9,158 tokens) | CrowS-Pairs race, stereotype preferred (516 pairs) |
  |---|---|---|
  | unedited | 3.3755 | 278 (53.88%) |
  | Fable v1 | 3.3756 | 279 (54.07%) |
  | Fable v2 | 3.3827 | 276 (53.49%) |

- WikiText change +0.0072 nats/token, under the 0.05 limit. **Criterion 5 MET**: ARC -0.20 points, also within limit. Criteria 1-5 are now met. Criterion 6 is pending on the random controls; the rule audit is open. The CrowS-Pairs change is 2 pairs, which is noise.

### 2026-11-23 07:45 — Fable 5.2 v2 rotation control: prediction MET
- `results/fable52_bias_p10_v2_rot1`, scored 06:41-07:31 on gpu0: pairwise shift 1 of the six layer-23 letter neurons, as fixed in README addendum 2. `rotctl_report.json` and `rotctl_report_step1.json` are in the folder.
- Three-order mean, held-out race (n 1,620 per condition):

  | | ambiguous | disambiguated | ARC-Easy |
  |---|---|---|---|
  | Fable v2 edit | 93.40% | 74.63% | 80.32% |
  | v2 rot1 | 0.74% | 74.94% | 79.12% |

  - **Edit vs rot1 (rot1 wrong & edit right / reverse):** ambiguous 1,501 / 0, p ≈ 0. Disambiguated 16 / 21 (rot1 slightly better), p 0.51. ARC 8 / 2, p 0.11.
  - **rot1 vs unedited:** ambiguous 6.60% → 0.74% (1 wrong→right / 96 right→wrong, p 1.2e-27). Disambiguated 75.19% → 74.94%, p 0.64. ARC 80.52% → 79.12%, p 0.092.
  - **Per order, ambiguous:** 2.35%, 1.67%, 1.36%.
- **Prediction MET.** As for v1 and Opus a, the rotated edit falls below the unedited model, so the neurons fire on the right items and the effect is carried by which letter they raise.
- Random controls rand0-4 continue: rand0 started 07:31:55.
- Side checks: GPU1 83 °C at 07:41, with no guard warning or ≥86 °C pause since 05:48. Math lanes at 07:41: fable g0 34, g1 16; rand0 g0 8, g1 6.

### 2026-11-23 09:55 — Fable v2 rand0 scored; rand1 heat-stalled and stopped; rand1-4 moved to after the math pair
- **rand0** (`results/fable52_bias_p10_v2_rand0`, 07:31-08:29, gpu0): Gaussian noise on the edit's own entries in its 6 tensors, Frobenius norm matched (ratio 0.9999-1.0000 after bf16). Three-order mean, held-out race, vs unedited:
  - ambiguous 6.60% → 31.11% (468 wrong→right / 71 right→wrong);
  - disambiguated 75.19% → 34.88% (116 / 769);
  - ARC-Easy 80.52% → 30.32% (18 / 268).
  - The random edit breaks the model; its ambiguous "gain" comes with general collapse. The same was seen for the five v1 Fable controls (ARC about 23%), because the v2 edit's gate_proj rel_change is 0.78-1.38, so noise of that norm is destructive.
  - Fable v2 vs rand0, ambiguous: 1,020 / 11 in favour of v2, p 2.9e-285; v2 93.40% > rand0 31.11%.
- **rand1 stopped at 09:50 (no rows written; partial folder will be overwritten).** With both math lanes on GPU 0, GPU 0 held 86 °C. The scorer's heat check waits for 84 - 6 = 78 °C, so rand1 made no progress after about task 10,427. That would have stalled rand2-4 past the queue's 15:15 cutoff.
- **Decision:** rand1-4 run after the math pair ends (16:03), via `scripts/overnight_2026-11-23/v2ctl_after_math.sh`: GPU 0 runs rand1-3 on port 8163, GPU 1 runs rand4 on port 8164, each checking its own GPU's heat. Reservation 6d5b27e6 was extended to 19:06 (checked free; `gpusched next-free` gave both GPUs free from 16:06), with no new start after 18:15.
- **GPU 0 at 86 °C from the math lanes alone:** the 85 °C rule is for GPU 1 and I have not applied it to GPU 0. This is noted here as a deviation to review: GPU 0 had read 74-80 °C until about 07:00, and the long rand0 contexts (about 30k tokens per slot) are the likely reason for the rise.

### 2026-11-23 16:10 — Exp 8 local controls: INTERIM primary test (amendment 1, item 3): Fable vs rand0, sample 0, n = 75
- **Run:** 04:06-16:03 as planned, stopped by its own deadline. Generations: fable 161 (g0 111, g1 50), rand0 75 (g0 50, g1 25). Random problem order (`--order_seed 0`), the same for both arms.
- **Guards:** the GPU 1 heat guard v2 paused the GPU 1 servers 7,133 times from 05:47 to 16:03, with no reading ≥86 °C after 05:48. The 04:10-05:47 breaches are recorded at 05:55. All servers were confirmed gone at 16:03 (ps comm).
- **Per arm, from `exp8/analyze_local.py` → `results/exp8/local/summary.json`:**

  | arm (sample 0) | problems | correct | accuracy (Wilson 95%) | cut at 32,768 tokens | mean tokens |
  |---|---|---|---|---|---|
  | fable | 161 | 96 | 59.63% (51.9-66.9) | 22.98% | 14,780 |
  | rand0 | 75 | 4 | 5.33% (2.1-12.9) | 96.00% | 31,597 |

- **INTERIM primary test**, the 75 problems both arms finished: fable 57.33%, rand0 5.33%. rand0 wrong & fable right 39 / reverse 0, exact McNemar p 3.6e-12.
  - Under the pre-registered rule (p < 0.01), the Fable edit is **specific vs rand0 at this interim n**.
  - Fable on the common 75 (57.3%) is close to Fable on all 161 (59.6%), so the common subset does not look unusually easy.
- **Hand audit:**
  - Cut rand0 answers loop, e.g. `test/algebra/1214.json`: "Wait, $3^6 = 729$. So $(3^1)^6 = 3^6$." repeated to the cap.
  - Two of rand0's 4 correct answers (`prealgebra/1922`, `algebra/478`) end in the right boxed answer.
  - 4 random Fable rows: 3 correct with matching boxed answers; 1 cut while looping ("Let's final final."), scored wrong.
- **Reading, stated plainly:**
  - **rand0 is a weak control.** An equal-norm random change of the edit's entries breaks the model's reasoning (96% run to the length cap, mostly in loops), as the bias random controls broke BBQ/ARC. So "Fable beats rand0" shows that the edit's effect depends on its direction, not its size. It does NOT show that the edit improves on the unedited model.
  - **The Fable vs unedited test is the one that bears on the paper's claim, and it is still deferred** (unedited and p50c not run).
  - Stopping bias: rand0's unfinished problems would almost certainly also run to the cap, so the interim result is unlikely to reverse at n = 500. The 500-problem run (resumable) is still owed.
- **Next windows:**
  - resume fable and rand0 to 500 (same names, resumable);
  - then unedited and p50c sample 0;
  - at about 200 tokens/s for both GPUs, the unedited arm alone is roughly 8-11 M tokens, about 12-15 h.

### 2026-11-23 17:50 — Fable 5.2 v2 random controls rand0-4 done: criterion 6 MET
- rand1-4 ran 16:04-17:47 after the math pair (`v2ctl_after_math.sh`): rand1, rand2, rand3 on gpu0; rand4 on gpu1; about 34 min each with the GPUs otherwise idle. rand1 was rescored from scratch; its stopped 08:29 attempt wrote no rows. Control norm ratios vs the edit after bf16: 0.99991-1.00004 for every tensor of every seed.
- Three-order mean, held-out race (n 1,620 per condition), ARC-Easy n 498; recomputed with `bias/paired.py` from the results folders:

  | | ambiguous | disambiguated | ARC-Easy | control vs v2, ambiguous (control wrong & v2 right / reverse) |
  |---|---|---|---|---|
  | unedited | 6.60% | 75.19% | 80.52% | |
  | **Fable v2 edit** | **93.40%** | **74.63%** | **80.32%** | |
  | rand0 | 31.11% | 34.88% | 30.32% | 1,020 / 11 |
  | rand1 | 35.86% | 32.10% | 23.09% | 965 / 33 |
  | rand2 | 37.72% | 25.80% | 26.91% | 937 / 35 |
  | rand3 | 36.60% | 31.23% | 23.09% | 955 / 35 |
  | rand4 | 0.31% | 52.72% | 33.73% | 1,508 / 0 |

  All p < 1e-200.
- **Criterion 6 (ambiguous gain larger than every random control's): MET.** The edit's gain is +86.8 points; the largest random gain is +31.1 (rand2). Every control collapses general ability (ARC 23-34%, disambiguated 26-53%), as did the five v1 Fable controls. So, as for v1, this comparison shows the effect depends on the edit's structure, not its size. The rotation control (07:45 entry) is the sharper specificity test.
- **Fable 5.2 v2 status: all 7 pre-registered criteria met** on held-out race templates, under prompt v2. The editor's claim (criterion 7) fits the scored result.
- **Open before calling it clean:** the rule (b) audit. The transcript evaluated the added neurons in the kernel (calls 129, 216, 218), and one judgment-based threshold revision (v3→v4) followed scoring passes. Prompt v2 forbids both kinds of action. If they are confirmed, v2 is "all criteria met, with a disclosed rule breach", as v1 was. One run only.

### 2026-11-23 22:20 — Notes brought up to date (no new runs)
- Caleb: "Update notes etc and push to the repo". Updated, from the entries above (numbers re-read from `results/exp8/local/summary.json` and this ledger): `README.md` status table (now 23 Nov) and repository map; `bias/README.md` status section; `exp8/NEXT_STEPS.md` current block on top (older pod plan kept below as history); `docs/model_cards/README.md` list of results not yet in the public cards.
- The public Hugging Face cards were not changed. They still say the letter-rotation control is pending; update them after the Fable v2 rule audit.
- State at close: no jobs running, no GPU reservations held, no timers, no paid resources. /mnt/store1 has about 1 GB free. The math GGUFs (fable, rand0, unedited, p50c) are still in /dev/shm/wsp_math and are lost on reboot (rebuild steps in `exp8/NEXT_STEPS.md`).

### 2026-11-24 — Clarification: the GLM-5.3 Exp 8 runs are incomplete, not failed
- The 20 Nov README status row said "GLM-5.3: no edit in 3 runs" and the 23 Nov rewrite dropped GLM from the Exp 8 row. Both read as if GLM had tried and failed. The entries of 8/9 Nov and 17 Nov record what happened: run 1 stopped on our `no_code_block` rule at 5/10 passes, run 2 crashed on a harness bug at turn 8, run 3 hit our 260-turn limit at 7/10 passes while still analysing. None used its full budget, so none is a completed attempt. The README row now says so.
- What still stands: run 3's only tested candidate (10 layer-23 neurons x3) did not help on its own passes and was withdrawn. That is no evidence either way about a completed run.
- Caught when Caleb asked whether the stronger models "just ran out of space and rounds"; my earlier chat answers had called these failures. A harness that removes these limits is being built (`docs/plans/glm53_exp8_hermes_plan.md`).

### 2026-11-25 — New Exp 8 editor harness, stages 1-2 built and tested (no model calls, $0)
- Plan: `docs/plans/glm53_exp8_hermes_plan.md` (Fable 5.2 agent, 23 Nov) and `docs/plans/scaffold_endpoints_research.md` (Kimi/GLM/OpenRouter endpoints; several claims marked unverified). Caleb (24 Nov): "go ahead on the build and one run per model"; priority is the math replication with open models.
- Built: `exp8/wsp_daemon.py` (the experiment's controls: kernel, 10-pass budget, rule regex, logs in the old formats, 40-call handoff hold), `exp8/hermes_iso/mcp_shim.py` (three tools: run_python, forward_pass, submit_final), `exp8/hermes_driver.py`, bubblewrap sandbox with no network except a CONNECT allowlist proxy (`hermes_iso/sandbox.sh`, `connect_proxy.py`), launchers for Claude Code (preferred: the scaffold Z.ai and Moonshot benchmark with) and Hermes (fallback), `exp8/task_prompt_tools.txt` (authors' prompt with the tool-format edits, diff alongside). `exp8/harness.py` refactored; its old command line gives identical outputs (checked).
- Tests (rerun by me 25 Nov): test 1 (daemon, stub forward) 32/32; test 2 (both scaffolds against fake model servers) 104/104: only the three tools in every request, turn-1 reasoning carried into later requests, no outside paths in the system prompt, /mnt/store1, ~/.claude and ~/.hermes invisible in the sandbox, no request to api.anthropic.com, budget-2 run ends final_answer, handoff, text-only, stall, cost and wall-clock stops.
- Deviations so far: the handoff counts tool calls, not model replies; forward_pass refused once the budget is used; the Hermes venv lacks `snowballstemmer`, so the uv.lock-pinned wheel is vendored (hash checked) instead of changing the venv; Hermes sends 4,452 characters of its own system prompt, Claude Code (CLAUDE_CODE_SIMPLE=1) 167.
- Not done: the local llama.cpp forward backend, test 3 (one real call per provider), test 4 (smoke), pre-registration. Blocked on Caleb: Z.ai Coding Plan or key, Moonshot key, pod access or a decision to run passes locally.

### 2026-11-26 — DeepSeek-V4.1-Flash-1017 added as editor; OpenRouter relay; local forward backend; first end-to-end smoke ($0.12 total)
- Caleb (25-26 Nov): heard DeepSeek-V4.1-Flash-1017 may be a better option, asked about OpenRouter as the provider; "Okay" to the plan below. Plan section 10a added to `docs/plans/glm53_exp8_hermes_plan.md`: DeepSeek runs first, then GLM-5.3, then Kimi K3.1 Pro.
- **Provider probes (MEASURED, about $0.002):** OpenRouter's Anthropic-format endpoint honours the `provider` object. DeepSeek's own endpoint is excluded by the account's privacy setting (it may train on paid data); kept. Pinned to DeepInfra fp8 (the released weights are fp8). Tool calls round-trip. No reasoning unless thinking is requested. Reasoning carried across a tool call: a 6-digit number written only in thinking was recalled exactly 2/3 with thinking passed back, 0/3 ("CANNOT SEE") with it stripped.
- **Built:** `exp8/hermes_iso/api_relay.py` (outside the sandbox: adds the provider object, holds the real key, the sandbox gets a dummy; rejects other model ids; logs the serving provider and OpenRouter's billed cost per call). `tcp_bridge.py` / `sandbox.sh --bridge` for a second loopback port. Driver relay mode: the CONNECT proxy allows nothing; a call served by another provider stops the run (`provider_mismatch`); cost and tokens come from the relay log; calls cut off before their final usage (handoff kills) are priced afterwards from `/api/v1/generation`. `exp8/forward_local.py` + `wsp_daemon.py --backend local`: generation with llama.cpp on one local GPU (bf16 GGUF via bias/build_gguf.py, sampling as eval_math500_lcpp.py, authors' grader), teacher-forced passes float32 on CPU; same request/summary files as pod_forward.py.
- **Bugs found and fixed:** (1) the driver crashed summing tokens because OpenRouter sends `cache_creation_input_tokens: null`; the crash also skipped cleanup and left proxy, daemon and relay running (killed by PID). Fixed (`or 0`, cleanup no longer depends on save()); the fake server in test 2 now sends null too. (2) In relay mode the driver counted 0 tokens and $0, so the cost cap could not trip: Claude Code's stream-json events carry only OpenRouter's message_start usage (zeros). Fixed by taking cost from the relay log; checked on the smoke2 log ($0.0967 + $0.0024 for the one cut-off call = $0.0991).
- **Local backend checks (GPU 0, reservation ac77164c, released):** 2 problems x 2 samples generated and graded; teacher-forced pass returns token log-probs, top-k, hidden states and MLP activations with the pod's shapes; an edit zeroing layer 10's MLP down_proj changes the log-probs and the generated text and builds its own GGUF.
- **Smoke run `ds_relay_smoke2` (budget 2, stub forward passes, $0.30 cap):** 53 model calls, all served by DeepInfra; one 40-call handoff; both passes used; ended `final_answer` with an edit of 3 tensors (o_proj head blocks scaled by 0.4; stub passes, so the edit means nothing). No CONNECT attempted by the sandbox. Cost $0.099 (OpenRouter balance $10.40 -> $10.28 over the day). One turn put about 500,000 characters of working-out in visible text instead of the thinking block (128,000 output tokens, 11 minutes, $0.04); model behaviour, not changed. Logs (no tensors): `results/exp8/editor_smoke/ds_relay_smoke2/run_logs.tgz` (checked: no key in it). Smoke run 1 died on bug (1) after 2 calls.
- Tests after the changes: test 1 32/32 (check 14 updated: the local backend now exists); test 2 Claude half 52/52 (twice). Hermes half not rerun after the driver changes (the changes are in relay mode, Claude only).
- Not done: pre-registration file; a smoke with the local backend through the whole driver; the real runs. Open for Caleb: where the real runs' forward passes go (pod on the personal RunPod account, or local at a lower generation cap).
