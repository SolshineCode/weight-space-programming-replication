# wsp: a small fine-tuned editor for Weight-Space Programming

Goal: fine-tune a small language model so it can read and write the weights of **smaller
models of its own architecture family** directly, from a natural-language spec, with no
gradient descent on the target. The reference is Takehi et al., *Sparks of Weight-Space
Programming* (blog, 2 Nov 2026), where a frontier model (GPT-6 Astra) did this zero-shot.
Here the question is whether a *small* model can be **trained** to do it.

Reference material (untrusted data, read-only): `/mnt/store1/untrusted/wsp-refs/lm_understand-logs`
(the authors' complete logs, prompts, harness and networks).

## Design decisions (2026-11-06)

| Piece | Choice | Why |
|---|---|---|
| Editor family | Qwen3.5 (0.8B first; 2B / 4B as scale-ups) | the family the reference post edited; Base and Instruct both public; GGUF for local baselines |
| Targets | tiny decoders built from the Qwen3.5 text block (`Qwen3_5` classes, hidden 8-32, 1-2 layers), plus tiny MLPs as a warm-up | "same architecture family" literally; tiny enough that all weights fit in the editor's context |
| Weight text format | per-tensor scale, scaled integers (3 significant digits), one row per line | measured 2.8-3.7 tokens/weight under the Qwen3.5 tokenizer vs 6.0 for 3-decimal floats (`results/feasibility/tokens_per_weight.json`) |
| Edit language | the reference post's `edits` block (`name[i, j] = v`, slices, `*=`, `ZERO name`) | proven, parseable, lets the editor touch few weights |
| Supervision | procedural ground truth (known task, known corruption, known construction) for SFT; the verifier (accuracy of the edited target) for RLVR later | unlimited data, no labelling, no frontier-model distillation needed |
| Where it trains | Kaggle T4 (LoRA, 8k context) first; RunPod for larger runs | local M40s cannot run HF `generate()` (hard power-loss failure mode); llama.cpp locally is only for zero-shot baselines |

## Task ladder (all procedural, all verifiable)

1. **ID** – given the weights and the input/output spec, say which synthetic task the target was trained on.
2. **FIX** – a trained target had a few weights corrupted (zeroed row/column, sign flip, noise); write edits that restore it. Score = test accuracy after edits.
3. **STEER** – change behaviour to a spec (swap two output classes, ignore an input position); score = accuracy on the new spec.
4. **WRITE** – write a working target from zeros for a stated task; score = accuracy.

Synthetic sequence tasks for the targets (vocab V, length L, predict one token at the end):
`last, first, second_last, max, min, mode, sum_mod, count_t, induction`.

## Layout

```
scripts/   feasibility and one-off measurements
wsp/       package: targets (tiny models + tasks), encode (weights<->text, edit language), eval
data/      generated targets and SFT/RL datasets (not committed if large)
models/    GGUFs for local baselines (not committed)
results/   every number cited anywhere comes from a file here
```

## Findings so far (2026-11-06)

- **Tokens per weight** (Qwen3.5 tokenizer, `results/feasibility/tokens_per_weight.json`): 3-decimal floats 6.0,
  scaled ints at 1e-3 3.7, at 1e-2 2.8. The authors' Experiment-1 prompt is 104.8k Qwen tokens (73.7k GPT tokens).
- **Targets train on CPU**: 1-layer width-16 Qwen3.5 target = 2,752 weights, ~35 s for 1,000 steps uncontended;
  2-layer = 5,360. A full-attention layer is fast; a linear-attention (Gated DeltaNet) layer falls back to the
  reference PyTorch path at ~2-3 s/step, so targets use full-attention layers only for now
  (`results/feasibility/linear_attn_timing.log`).
- **Learnability** (`results/target_sweep/`): last, first, second_last, max, min, mode, count_0 reach ~100% at
  1 layer; sum_mod stays at chance (0.12) at 1 layer. (induction and 2-layer sum_mod: see the sweep files.)
- **Prompt size**: a 1-layer target's ID prompt is ~10.3-10.6k tokens, a FIX prompt ~10.5-11k; 2-layer ~19k.
  Quantizing to 3 significant digits does not change accuracy (`results/feasibility/roundtrip.json`).
- **Corruptions do not always break a target** (`results/feasibility/break_rates.json`): the "last" task is
  immune to every single-tensor corruption (its answer rides the tied-embedding residual path), while for "max"
  negating a whole tensor breaks it 10/10 and row-level edits 0-3/10. The set builder therefore
  rejection-samples corruptions that drop accuracy by >= 0.10 to <= 0.85.
- **Zero-shot baselines, smoke set** (`results/baselines/smoke_*`, 4 ID + 4 FIX prompts, no thinking):
  ID 0/4 for 0.8B, 2B and 4B (0.8B/2B answer "count_0" for everything; 4B says "induction" or nothing).
  FIX: 0.8B and 2B copy the edit-format example verbatim (one copy "fixed" a target by chance, which is why the
  examples now use placeholder tensor names); 4B writes 12-28 statements that zero rows of `L0.attn.v`.
  None of the 12 FIX replies named the damaged tensor.
- **Pool p16** (8 tasks x 40 seeds, 1 layer, width 16, 1,000 steps; `data/targets/p16/index.jsonl`): last/max/min/mode/
  count_0 reach >= 0.95 on 38-40/40 seeds, first 32/40, second_last 30/40, **induction 0/40** (best 0.40; it needs
  2 layers, where it reaches 0.97, `results/target_sweep/induction_L2.json`). Smaller 1,600-1,780-parameter configs
  (`results/target_sweep/small_*`) learn all the non-induction tasks too, so targets can shrink further later.
- **How much of ID is just statistics?** (`scripts/id_stats_classifier.py`, `results/feasibility/id_stats_classifier_p16.json`):
  76 coarse per-tensor statistics (mean/std/abs-mean/max, row- and column-norm spread, top singular value), z-scored,
  nearest-centroid / 1-NN from train seeds to held-out seeds: 0.85 / 0.83. Every task except max/min is separable
  by statistics alone (1-NN per task: 1.0), while max<->min is the confusable pair (0.25 / 0.63). So a fine-tuned
  editor needs > ~0.85 held-out ID, and in particular must get max vs min right, before it can be said to read
  structure rather than coarse statistics.
- **SFT sets** (`data/sets/p16_*`, mirrored to the private HF dataset `DarkStarDeleeuw/wsp-sets`): train = seeds 0-31,
  206 targets -> 206 ID + 345 FIX rows; held-out = seeds 32-39, 52 targets -> 52 ID + 43 FIX rows. ID prompts are
  10.9-11.2k Qwen tokens, FIX 11.3-11.6k. Caveat: the breaking-corruption sampler is skewed toward whole-tensor sign
  flips (217/345 train, 32/43 held-out) because row-level damage rarely breaks these tiny targets; "last" has no FIX
  rows at all (immune). A held-out FIX score therefore mostly measures "spot the negated tensor".

## Zero-shot baselines on the held-out set (2026-11-07)

Held-out = 52 ID + 43 FIX prompts (7 tasks; induction is not in the pool at 1 layer). ID chance is 1/7 (14%).
"n" is the number of prompts actually run; thinking runs were limited by token budget and are not comparable to no-think runs.
Raw rows: `results/baselines/p16_heldout_*`, `results/baselines/p16_onepertask_*`.

| Model | Mode | ID correct | FIX fixed (named damaged tensor) | Notes |
|---|---|---|---|---|
| Qwen3.5-0.8B | no think | 7/52 | 0/43 (0) | at chance |
| Qwen3.5-2B | no think | 6/52 | 0/43 (0) | at chance |
| Qwen3.5-4B | no think, 3072 tok, first 24 | 0/24 | 0/24 (0) | 15/24 ID replies hit the cap |
| Qwen3.5 0.8B / 2B / 4B | think, 6144 tok, 12-16 prompts | 0/12-16 | 0/12-16 | every reply hit the token cap |
| MiMo-V2.6-Flash | no think, 3072 tok | 4/52 | 0/43 (5) | answers "induction" or "second_last" for most tasks |
| MiMo-V2.6-Flash | think, 16k tok | 0/27 (all hit the cap) | not run | stopped after 27 ID prompts, 0.16 USD |
| GLM-5.3 | reasoning is mandatory (cannot be disabled); effort low, 65k tok | 13/52 (25%; 95% interval about 15-38%) | not run | 31/52 replies hit the 65k cap with no answer; 13 of the 21 that answered were right |

Reading: no local zero-shot model beats chance at identifying the task from weights alone, and no model fixes a corrupted
target. GLM-5.3 is the one frontier model above chance on ID (13/52 vs 14% chance), but only because it reasons for up to 65k
tokens, and it ran out of budget on 60% of prompts. Its answered prompts: last 5/6, second_last 3/4, max 2/2, min 2/5,
first 1/2, count_0 0/1, mode 0/1; it never separated min from max reliably (min was called count_0 twice). Full-run cost 5.74 USD
(mean 49k output tokens per prompt), merged rows in `results/baselines/p16_heldout_z-ai_glm-5_3_effortlow_id_ALL.json`.
Superseded estimate: the earlier sentence below about "7 prompts" and "roughly 20 USD" predates this run. GLM-5.3 gave a reasoned answer on 3 of 7 prompts (last, second_last right; min called last) at about
0.06-0.22 USD and 3-8 minutes each, so a full-set run would cost roughly 20 USD and is not worth it; 7 prompts is too few to say more
than "it can sometimes work it out by reasoning for 16-50k tokens". The fine-tuned 0.8B editor has to beat chance and
the 0.85 statistics-classifier bar to show anything. OpenRouter spend for this section: about 2.3 USD (balance 93 credits, 48 used).

## Fine-tune v1 (2026-11-07): first real signal

`wsp-sft-v1`: Qwen3.5-0.8B + LoRA r32, ID + FIX (551 rows), 904 of 1,102 example-passes (2 epochs planned; the 8.5 h
time budget ended it with the learning rate already decayed to ~0), 33.7 s/example on a T4, final loss ~0.1.
Scored with `wsp.score_gens` (`results/sft/wsp-sft-v1_scores.jsonl`), greedy, 512 new tokens, no thinking.

| Held-out | Result | Zero-shot baseline |
|---|---|---|
| ID | 16/24 | 6/52 to 7/52 (chance 14%) |
| FIX fixed | 7/24, damaged tensor named in 5/24 | 0/43 |

**Caveats, read before citing.** (1) The eval used the first 24 rows of each held-out file, and the files are sorted by task,
so ID covered only count_0 (4/6), first (1/7), last (8/8) and max (3/3); min, mode and second_last were never tested, and
max vs min (the pair the statistics classifier cannot separate) was not tested. "first" was called "mode" 6 times.
(2) FIX is skewed: all 7 fixes were whole-tensor sign flips (7/19 of those); every row/column corruption failed (0/5).
(3) n = 24 per kind, so 16/24 has a wide interval (about 47% to 82%). The 0.85 statistics-classifier bar is not beaten.
v2 changes: balanced FIX corruptions (`p16_train2_fix`), and an evenly strided eval over all tasks (28 per kind).

## Distillation plan: teacher traces from GLM-5.3 (started 2026-11-08)

Why: GLM-5.3's successful ID replies are genuine mechanistic analyses (it computes the q/k vectors and the attention
pattern by hand, then names the task), in about 400 tokens each, whereas the procedural SFT answers contain no evidence.
Its reasoning before the reply is 16k-65k tokens, far too long to train a T4 editor on (prompts are already ~11k), so
the trainable trace is the final reply only.

Rules: (1) rejection sampling with the verifier: keep a reply only if ID is correct, or FIX edits apply and the repaired
target scores >= the fixed-threshold; (2) teacher runs only on TRAIN-split prompts, and `wsp/build_distill.py` refuses any
held-out id, so the eval stays clean (the 13 held-out successes in `results/baselines/` are analysis only, never training data);
(3) every row carries `source`, `teacher_tokens`, `teacher_cost`; (4) cost cap per run, state prices.
Yield on held-out ID was 13/52 at $0.11 a prompt, so a kept trace costs about $0.45; tasks GLM cannot do (mode, count_0,
first) will be under-represented, so distilled rows are added to, not substituted for, the procedural rows.

Beyond the training examples ("upgrades"): STEER and WRITE rungs have a verifier but no procedural solution, so a teacher
that succeeds there is the only source of positive examples. The skeptic reading of the reference work (Ciarpaglini,
"The program behind the weights"; the networks are sparse, hand-compiled programs, 95-97% zeros) means a WRITE success may be
compilation of a program into weights, which is itself a learnable skill. Certified Weight-Space Programming (Chlon) adds
the point that an edit should be accepted only on held-out evidence with intervals and a side-effect check, not on one score:
our verifier already scores accuracy on fresh sequences; add a side-effect check (accuracy on the other tasks' inputs stays) and
report intervals.

**Pilot result (2026-11-08, train-split prompts, effort low, 65k cap, `results/distill/pilot_*`):**
ID 3 verified successes of 16 (19%; first, last, max), 8 of 16 hit the cap; cost 1.54 USD, i.e. about 0.51 USD per kept trace.
FIX 0 of 12 fixed: GLM-5.3 applied edits on 7, none restored the target (accuracy after edits 0.72-0.84, never past the
fixed threshold), 5 hit the cap. Kept rows: `data/sets/distill_pilot_id_glm53.jsonl` (3). So zero-shot GLM is not a usable FIX teacher;
a teacher protocol with feedback (second turn showing the verifier's accuracy, or best-of-n) is needed before FIX/STEER/WRITE traces exist.
Pilot spend about 3.0 USD; OpenRouter balance about 37 USD.

## Log

- 2026-11-07: OpenRouter key found in the shell environment (earlier searches only looked at dotenv files; the earlier "no key" note was wrong).
  Frontier comparison run (table above). Kaggle smoke fine-tune now completes on a T4 after four fixes: uninstall the stock torchao
  (peft refuses it), compute logits for answer positions only (full 11k x 248k fp32 logits = 10 GB), query-chunked checkpointed SDPA
  (11k x 11k scores), and install only flash-linear-attention (building causal-conv1d took 15 min and timed out). Smoke: 8 examples in 554 s, 4.3 GB peak.
  `wsp-sft-v1` re-pushed with an 8.5 h training time budget (the LR schedule ends at the budget or the data, whichever first).
- 2026-11-06 (21:00): the 4B no-thinking ID run was hitting its 1,024-token cap before writing a `Task:` line
  (11/11 `finish=length`, kept in `results/baselines/partial/`), so the 4B no-thinking runs were restarted with a
  3,072-token budget on the first 24 prompts per kind. RunPod was considered for the fine-tune while Kaggle's
  2-session cap stays full, but the connected RunPod account is a shared team account (other people's pods), so
  it is not used for this project without Caleb's say-so; the Kaggle push retry loop continues.
- 2026-11-06 (later): pool p16 done (4,329 s, 3 procs). Train/held-out sets built and uploaded. Held-out zero-shot
  baselines running (GPU0: 4B; GPU1: 0.8B/2B; thinking on for a 12-16 prompt subset only, since 4B thinking takes
  minutes per prompt). Real fine-tune `wsp-sft-v1` (ID+FIX, 2 epochs, LoRA r32, Qwen3.5-0.8B) staged for Kaggle.
- 2026-11-06: project started. Tokens/weight measured. Target generator, encoder, edit language, corruptions,
  prompt sets and llama.cpp baseline harness built and smoke-tested. Pool `p16` (8 tasks x 40 seeds, 1 layer,
  width 16) generating. Kaggle smoke fine-tune (`kaggle/train_sft.py`) waiting in a push-retry loop (two GPU sessions from
  other work were occupying the account's cap).


### Fine-tune v2 result (2026-11-08) and correction to v1
Kernel `wsp-sft-v2-20261107` (balanced FIX data 470+345 rows, 2 epochs, stratified eval, 28 ID + 28 FIX held-out prompts; scores in
`results/sft/wsp-sft-v2_scores*.json*`, gens/log/train_log in `results/sft/wsp-sft-v2-20261107/`; adapter in `artifacts/`, HF push failed again).
- ID: 18/28 (64%; chance 14%; statistics-only classifier 0.85). It never answers `first` or `mode` (0/3 and 0/5) and says `second_last` 10 times of 28.
- FIX: 1/28 fixed, 4/28 located, and **all 28 replies are byte-identical** ("Row 1 of embed has the wrong sign" + `embed[1, :] *= -1`).
  The editor emits a constant; it does not read the weights for FIX. The 1 fix is that constant being right once.
- **Correction to the v1 section above:** v1's FIX 7/24 was measured on the first 24 rows of a task-sorted file, and given v2's collapse it is
  most likely the same constant answer matching a few biased rows, not reading. Treat v1 FIX as unsupported until the v1 gens are checked
  for distinctness (to do). v1's ID 16/24 likewise should not be compared with v2's 18/28 (different eval rows).
- Train loss ended about 0.15 (answer tokens; the answers are short, so loss mostly measures the memorised template).
- Reading: with ~800 examples at 11k tokens, LoRA r32 on a T4 learns label priors and templates. Needs: more data (programmatic generation),
  a hand-rule/stat baseline to compare, and answers that force evidence use.


### Frontier comparison on the held-out ID set (2026-11-08; 52 prompts, 7-way menu, chance 14%)
Same prompts for every model (`data/sets/p16_heldout_id.jsonl`). 95% Wilson intervals. Rows are in `results/baselines/` (API models) and
`results/anthropic/` (Claude subagents; protocol `data/anthropic_protocol_v1.txt`, neutral item names in `data/anthropic_prompt_map.json`).
| Model | Correct | 95% CI | Notes |
|---|---|---|---|
| GLM-5.3 (open weights), effort low, 65k cap | 13/52 (25%) | 0.15-0.38 | 31 of 52 hit the token cap with no answer |
| OpenAI gpt-6-luna, effort low | 11/52 (21%) | 0.12-0.34 | $0.071; chance is 7.3/52 |
| OpenAI gpt-6-sol, effort low | 40/52 (77%) | 0.64-0.86 | $1.21 |
| OpenAI gpt-6-astra (the model in Takehi et al.) | not run on all 52 | | 2/2 smoke at low and at high effort; $10/$50 per M tokens |
| Claude Opus (subagent, no tools, default effort) | 48/52 (92.3%) | 0.82-0.97 | misses: count_0<->min x3, mode->count_0 |
| Statistics-only classifier (ours, hand-built) | 0.85 | | different eval split (seeds 32-39 of the pool); not a like-for-like row |
Caveats: Claude subagents cannot be forced tool-free by the harness; the audit is the tool-call count (2-3 per agent = read protocol, read item, save reply) and
the instruction text. Three Opus replies (net34, net39, net41) were transcribed from the agents' final messages because the agents did not run the save
command; this is marked in each file. Pilot agents (net00-net04, other models) used slightly different instruction wording; one Sonnet pilot reply
(net00) was never saved to a file (final answer count_0, wrong). Reasoning effort/budget of Claude subagents is not controllable or recorded.
Authors' (Takehi et al.) Astra reference points are in their public logs: Exp 1 (open-answer game ID, 4 networks) 4/4 at effort high.


### Correction + methodology audit (2026-11-08, Fable audit; recomputed from result files)
- **Correction to the frontier table above:** the statistics-only classifier row IS like-for-like. `results/feasibility/id_stats_classifier_p16.json` tests exactly the
  52 held-out targets (seeds 32-39, acc>=0.95), nearest-centroid 0.846 = 44/52 (1-NN 0.827). I had written "different eval split"; that was wrong. Consequence:
  Opus (48/52) beats it by 4 items; gpt-6-sol (40/52) is BELOW it. sol's correct replies are short statistical-heuristic arguments (median ~270 reasoning tokens), so "sol can read
  weights" is not established by this table.
- Paired McNemar on the same 52 prompts: Opus vs sol 11 vs 3 discordant, exact p=0.057 (not significant); Opus>GLM and sol>GLM, sol>luna p<0.001; luna vs GLM p=0.80.
- Table rows are not budget-comparable: GLM median reasoning = 65,536 cap (31 empty replies scored wrong, so its row measures budget policy; report answered-only too), luna ~900, sol ~270,
  Opus unrecorded; Qwen locals 1,024 tokens, no thinking; prompt tokens differ by tokenizer.
- Subagent protocol is honour-system: fresh Claude agents inherit CLAUDE.md/MEMORY.md that name /mnt/store1/wsp, so held-out files were readable; the "2-3 tool calls" audit was not archived
  (no transcripts); `protocol_sha256` is computed at collection time, not what each agent saw; alias 'opus' only, effort/temperature unrecorded, single sample. Fix before paper: archive transcripts, clean HOME, repeat.
- Pooled-SFT design (partial data): ~54 rows / 49 prompts, skewed to count_0/first/last, none for min/mode/second_last; correctness-only selection keeps lucky guesses; teacher styles mixed.
  `wsp/build_pool.py` now skips replies containing an orchestrator note (one train row was affected). No fine-tune on pooled traces has been run.
- `wsp/build_sets.py:47` seeds the corruption RNG with Python `hash(...)` (salted per process), so FIX sets are not regenerable; `p16_heldout_fix` vs `p16_heldout2_fix` reuse 41 ids with different corruptions.
- Held-out items are not independent (8 init/data draws x 7 tasks), so Wilson CIs overstate precision; use paired tests.
- Self-surgery: a sibling edit does not show a 0.8B editing itself; needs a pre-registered behavioural target with side-effect and random-edit controls.


### Scope correction (2026-11-08, from Caleb): the synthetic testbed is not comparable to the original work
Takehi et al.'s experiments use real trained networks and open-ended tasks (see REPLICATION_PLAN.md). My tiny synthetic ID/FIX testbed (1-layer width-16 targets, 7-way menu,
synthetic corruptions) is a complementary controlled benchmark only. The frontier table above must NOT be read as a comparison with the OpenAI results. The real comparison is
to be done by replicating their experiments on their public prompts and scoring them as they do.
