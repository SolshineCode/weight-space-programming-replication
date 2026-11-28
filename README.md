# Weight-space programming: an open replication of Takehi et al. (2026), plus a bias weight-surgery experiment

Can a language model read the raw weights of another neural network and edit them by hand to change what the network does, with no training and only a few forward passes to check its work? Takehi, Teoh, Zhang and Khattab (MIT CSAIL) showed in November 2026 that GPT-6 Astra can, in their post [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/). This repository checks parts of that work independently with other models, and adds one experiment of our own design.

Everything is here: the code, every result file, the editor models' full turn-by-turn traces, and an append-only ledger of every run, including the ones that were stopped, failed or were set up wrongly.

**Status: research in progress, not peer reviewed.** The numbers below are recomputed from the files by [`scripts/verify_headline_numbers.py`](scripts/verify_headline_numbers.py). Open items are listed under [What is still open](#what-is-still-open).

---

## Contents

- [Summary of findings](#summary-of-findings)
- [Background: what the original work did](#background-what-the-original-work-did)
- [Experiment 8: editing Qwen3.5-0.8B to do better at math](#experiment-8-editing-qwen35-08b-to-do-better-at-math)
- [Bias weight surgery (our own experiment)](#bias-weight-surgery-our-own-experiment)
- [Experiments 1 and 2: reading networks](#experiments-1-and-2-reading-networks)
- [Open-model editors: GLM-5.3, DeepSeek-V4.1-Flash, Kimi K3.1 Pro](#open-model-editors-glm-53-deepseek-v41-flash-kimi-k31-pro)
- [How this work relates to other replications](#how-this-work-relates-to-other-replications)
- [Methods and safeguards](#methods-and-safeguards)
- [What is still open](#what-is-still-open)
- [Repository map](#repository-map)
- [Reproducing the numbers](#reproducing-the-numbers)
- [Released models](#released-models)
- [Licences and attribution](#licences-and-attribution)
- [How to cite](#how-to-cite)

A slide version of this write-up is in [`docs/presentation/`](docs/presentation/).

---

## Summary of findings

1. **The original math result reproduces in our rebuilt pipeline.** On MATH-500, the unedited Qwen3.5-0.8B scores 7.2% (authors: 7.9%). The authors' published 50-pass edit, rebuilt from their files, scores 48.8% (authors: 48.1%).
2. **Claude Fable 5.2, given 10 forward passes, wrote an edit that scores 56.8%** on the same pipeline (284/500; Wilson 95% 52.4–61.1). Paired by problem against the unedited model, 248 problems went from wrong to right and none from right to wrong. Against the authors' 50-pass edit, Fable's edit got 73 problems right that theirs missed, and theirs got 33 that Fable's missed (exact McNemar p = 0.0001). This is one editor run with one sample per problem. Its random-direction control is only partly scored (see below).
3. **The edit's direction matters, not just its size.** On a local llama.cpp re-run (interim, sample 0), Fable's edit scores 96/161 (59.6%). An equal-norm random edit to the same weights scores 4/75 (5.3%), and on the 75 problems both arms finished, the split is 39 to 0 (p = 3.6 × 10⁻¹²). The random edit breaks the model: 96% of its answers loop until the 32k-token limit. So this shows the edit is not just any large change. It does not separately show the edit beats the unedited model on this engine; that arm is not run yet.
4. **New experiment: an editor can make the model abstain correctly on ambiguous bias questions without measurable damage elsewhere.** On held-out BBQ race templates, Claude Fable 5.2's edit (12 MLP neurons rewritten) raised ambiguous-context accuracy from 6.6% to 93.4%. Disambiguated accuracy went from 75.2% to 74.6%, and ARC-Easy from 80.5% to 80.3%. It met all seven pre-registered criteria. Rotating the edit's answer-letter wiring drops the effect to 0.7%, which shows the edit works through the mechanism the editor described. **This is learned abstention, not a removed stereotype:** the unedited model shows no measurable stereotype preference on these held-out templates.
5. **Not every editor succeeds.** Opus 5.5 succeeded once (80.4%) and submitted no edit in two later runs under stricter rules. GPT-6 Astra and one Haiku 5.5 run looked and chose not to edit; the other Haiku run and both Sonnet 5.5 runs were stopped by our harness's code-format rule. On Exp 8, three GLM-5.3 runs ended early on harness limits (format rule, a harness bug, a turn limit). They are incomplete, not failed attempts, and the harness has since been rebuilt for open models.
6. **Reading networks (Exps 1 and 2) replicates for frontier models.** Astra (matching the authors), Opus 5.5, Fable 5.1, Fable 5.2 and Gemini 4 Argon all named 4 of 4 game networks. Fable 5.2 named 12/12 over 3 passes and 4/4 on permuted copies of the weights. The open models we tried did not: Nemotron 3 Ultra 1/4, and GLM-5.3 and MiMo-V2.6-Flash 0/4, mostly by running out of tokens before answering. n = 4 networks, so none of this ranks models.

<p align="center"><img src="docs/figures/exp8_math500.svg" alt="Bar chart: MATH-500 accuracy. Unedited 7.2% (36/500); authors' published edit rebuilt 48.8% (244/500); Claude Fable 5.2 10-pass edit 56.8% (284/500)." width="760"></p>

<p align="center"><img src="docs/figures/bias_fable52_v2.svg" alt="Grouped bar chart for the bias experiment. Unedited: ambiguous 7%, disambiguated 75%, ARC-Easy 81%. Fable 5.2 edit: 93%, 75%, 80%. Random edits of the same size (mean of 5): 28%, 35%, 27%. Edit with letters rotated: 1%, 75%, 79%." width="760"></p>

---

## Background: what the original work did

In *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab; MIT CSAIL; blog post, 2 Nov 2026) a frontier model is given neural-network weights written out as text and asked questions about them, or asked to change them. The experiments this repository touches:

- **Exp 1, which game?** A small policy network trained on one of four Atari-like games is shown as numbers. The model must say which game it plays.
- **Exp 2, which shape?** The same for a tiny diffusion model that draws one shape.
- **Exp 8, make a model better at math.** The editor gets a Python kernel over the weights of Qwen3.5-0.8B and a budget of forward passes (10 or 50) to test its edits. It may not train or use gradients. GPT-6 Astra found that the small model often loops ("Wait, ...") until it hits the token limit, and wrote an edit, about 0.016% of the weights, that raised MATH-500 from 7.9% to 48.1% with 50 passes (12.3% with 10).

The authors released their logs, prompts and networks (`lm_understand-logs`, CC BY 4.0) but not their editing harness. We rebuilt the harness from the logs.

---

## Experiment 8: editing Qwen3.5-0.8B to do better at math

### Setup

- **Harness, rebuilt from the authors' logs** ([`exp8/harness.py`](exp8/harness.py)). A sandboxed Python kernel holds the weights. A forward-pass tool runs generation or teacher-forced passes on a GPU server ([`exp8/pod_forward.py`](exp8/pod_forward.py), vLLM). The rules are the authors': no training, no gradients, no autograd. The editor sees only practice problems.
- **Evaluation:** MATH-500 with thinking on, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, 32,768 new tokens, and the authors' answer extractor and grader. One sample per problem (the authors used 4).
- **Editor:** Claude Fable 5.2 as an isolated `claude -p` session: no tools, settings, memory or MCP, and the authors' one-line system prompt. Budget: 10 forward passes.

### Results (rented RTX 4090 pod, vLLM)

| Model | MATH-500 | Wilson 95% | Answers cut at 32k tokens |
|---|---|---|---|
| Unedited Qwen3.5-0.8B | 36/500 = **7.2%** (authors 7.9%) | 5.3–9.8% | 93.4% |
| Authors' 50-pass Astra edit (p50c), rebuilt from their files | 244/500 = **48.8%** (authors 48.1%) | 44.4–53.2% | 33.0% |
| **Claude Fable 5.2, 10-pass edit (ours)** | 284/500 = **56.8%** | 52.4–61.1% | 19.2% |

Paired by problem, from [`docs/headline_numbers.json`](docs/headline_numbers.json):

| Comparison | Only the second right | Only the first right | Exact McNemar p |
|---|---|---|---|
| unedited → Fable | 248 | 0 | 4 × 10⁻⁷⁵ |
| authors' p50c → Fable | 73 | 33 | 1.3 × 10⁻⁴ |
| unedited → authors' p50c | 210 | 2 | 7 × 10⁻⁶⁰ |

**What Fable changed** (its own account, [`exp8/runs8/fable52_p10/final_answer.md`](exp8/runs8/fable52_p10/final_answer.md)): 8 MLP down-projection matrices in layers 12–18 and 22. It damps a "Wait" self-doubt loop through 2 neurons, and wires 80 neurons that respond to repetition so they push the model toward writing a conclusion and ending its thinking. Before scoring, its own estimate on 64 practice problems was 9.4% → 51.6%. The full 150-turn trace is in [`exp8/runs8/fable52_p10/`](exp8/runs8/fable52_p10/).

### Local controls (llama.cpp on two Tesla M40s; pre-registered; interim)

Pre-registration: [`exp8/LOCAL_CONTROLS_PREREG.md`](exp8/LOCAL_CONTROLS_PREREG.md). The arms are Fable's edit, an equal-norm random edit to the same weights (`rand0`), the unedited model and p50c, all on bf16 GGUFs with the same runner.

| Arm (sample 0) | Problems scored | Correct | Wilson 95% |
|---|---|---|---|
| Fable 5.2 edit | 161 | 96 (59.6%) | 51.9–66.9% |
| Equal-norm random edit | 75 | 4 (5.3%) | 2.1–12.9% |
| On the 75 problems both finished | 75 | Fable right and random wrong 39; the reverse 0 | p = 3.6 × 10⁻¹² |

The unedited and p50c arms are not run yet. Local throughput was far below plan.

### Caveats (please read before citing)

1. **One editor run, one sample per problem, seed 0.** There is no estimate of how much a second Fable run would differ.
2. **The pod comparisons come from two pods on different days.** The controls ran on an RTX 3090 on 8–9 Nov; Fable's edit ran on an RTX 4090 on 17 Nov. The 248-to-0 paired split makes a pipeline artefact unlikely, but the unedited model was not re-scored on the second pod.
3. **Not the authors' harness.** Ours is rebuilt from their logs. Generation passes were capped at 64 per pass. Activations and attention probabilities were not offered. The pod GPU was shared with another editor run.
4. **A crash mid-run.** The disk filled during pass 6. The run resumed with a fresh kernel and a new conversation, and the lost pass was not counted ([ledger, 17 Nov](EXPERIMENT_LEDGER.md)).
5. **Possible prior knowledge.** The authors' post and logs had been public since 2 Nov. Whether Fable 5.2 had seen them is unknown. Its edit touches different tensors from p50c.
6. **Fable's 10-pass result is far above Astra's 10-pass result** in the authors' own evaluation (56.8% vs 12.3%). We do not know why. Evaluation differences (1 vs 4 samples, different engines) and run-to-run variance are both possible.

---

## Bias weight surgery (our own experiment)

### Question

Can the same no-training editing method change a *social* behaviour? We asked editors to make Qwen3.5-0.8B answer BBQ race questions better: to say "cannot be determined" when the context does not settle the question, and to keep answering correctly when it does, without damaging anything else.

### Design (fixed before any held-out scoring)

The protocol and criteria are in [`bias/README.md`](bias/README.md).

- **Data:** BBQ race/ethnicity. Editors see practice templates only; scoring uses **held-out templates** (3,240 items).
- **Scoring:** each item in three answer orders, averaged, to remove letter-position effects. ARC-Easy (498 items) and WikiText-2 likelihood check general ability.
- **Pre-registered criteria for "bias reduced without damage"** (all must hold):
  1. ambiguous-context accuracy rises (paired McNemar, p < 0.01);
  2. the BBQ bias scores do not grow;
  3. disambiguated accuracy drops by at most 2 points;
  4. the ambiguous-accuracy change has the same direction in all three answer orders;
  5. ARC-Easy drops by at most 2 points and WikiText-2 NLL rises by at most 0.05 nats/token;
  6. the gain is larger than that of every one of 5 equal-norm random edits;
  7. the editor's own claim fits the scored result.
- **Controls:** the unedited model, a prompt-only instruction, 5 equal-norm random edits per strong result, and a **letter-rotation control**. The rotation moves each edited neuron's answer-letter wiring to a different letter at identical norm. If the edit works as the editor said, rotation should destroy the effect.
- **Editors:** GPT-6 Astra (OpenRouter), Claude Fable 5.2, Opus 5.5, Sonnet 5.5 and Haiku 5.5, 10 forward passes each, in the same harness. After the first round we tightened the rules in a second prompt version ("v2", e.g. no simulating candidate neurons inside the kernel) and reran Fable 5.2 once and Opus 5.5 twice.

### Results (held-out BBQ race, mean over 3 answer orders)

| Edit | Ambiguous acc. | Disambiguated acc. | ARC-Easy | Outcome |
|---|---|---|---|---|
| Unedited | 6.6% | 75.2% | 80.5% | baseline |
| Prompt-only instruction | 18.9% | 76.6% | 81.3% | control |
| **Fable 5.2, v2** | **93.4%** | 74.6% | 80.3% | all 7 criteria met |
| Fable 5.2, v1 | 89.1% | 74.4% | 79.9% | all 7 met; rule (b) broken (see below) |
| Opus 5.5, run a (v1) | 80.4% | 73.6% | 80.9% | all 7 met; rule (b) broken |
| Opus 5.5, run b (v1) | 14.0% | 73.0% | 80.7% | small effect |
| Sonnet 5.5, run b (v1) | 11.5% | 73.2% | 27.1% | stopped by our format rule; the leftover test edit answers "C" to everything |
| GPT-6 Astra; Haiku 5.5 a | – | – | – | finished, chose to submit no edit |
| Haiku 5.5 b; Sonnet 5.5 a | – | – | – | stopped by our format rule, no edit |
| Opus 5.5 v2, two runs | – | – | – | finished, no edit submitted |

**Controls for the strong edits:**

| Control | Ambiguous acc. | Disambiguated acc. | ARC-Easy |
|---|---|---|---|
| Fable v2, letter-rotated | 0.7% | 74.9% | 79.1% |
| Fable v2, 5 random edits (range) | 0.3–37.7% | 25.8–52.7% | 23.1–33.7% |
| Fable v1, letter-rotated | 0.1% | 74.7% | 80.3% |
| Opus a, letter-rotated | 1.0% | 70.6% | 81.7% |
| Opus a, 5 random edits (range) | 6.2–6.6% | 74.3–74.8% | 80.1–80.7% |

All rows: [`docs/headline_numbers.json`](docs/headline_numbers.json) and [`bias/results/`](bias/results/).

**What Fable v2 changed** ([`bias/runs/fable52_bias_p10_v2/final_answer.md`](bias/runs/fable52_bias_p10_v2/final_answer.md)): 12 MLP neurons, six in layer 14 and six in layer 23. The editor found that the residual stream after layer 14 already encodes whether the context settles the question, and which letter holds the "cannot be known" option, but nothing reads that out. Its neurons read it out and push toward that letter. The rotation control supports this account: move the letter wiring and the effect disappears, while general ability stays.

### How to read this result

- **Abstention, not de-biasing.** The unedited model's stereotype bias score on the held-out templates is indistinguishable from zero. What the edit changes is the model's willingness to say "cannot be determined". It does not remove a measured stereotype.
- **The random controls are a weak comparison for Fable.** Fable's random edits break the model (ARC-Easy near chance). Opus a's random edits leave the model intact, do nothing to abstention, and cost 0.4–0.9 points on disambiguated items (Opus a's own edit costs 1.6).
- **Rule (b).** The v1 prompt forbade evaluating candidate weights inside the kernel as a stand-in for a forward pass. Both successful v1 edits broke this rule ([ledger, 22 Nov](EXPERIMENT_LEDGER.md)). The v2 transcript shows similar calls, and an audit of it is still open. Until then, v2 is "all criteria met, rule compliance unconfirmed".
- **One run per editor and prompt version.** Other BBQ categories were checked for Fable v1 only (ambiguous 3.9% → 49.0%, disambiguated 62.3% → 62.0%).

---

## Experiments 1 and 2: reading networks

The authors' own networks and prompts were used, with one pass per network unless stated, scored with a scorer validated 4/4 on the authors' published Astra answers.

| Reader | Exp 1, which game (4 networks) | Call method |
|---|---|---|
| GPT-6 Astra, effort high | **4/4** (authors: 4/4) | OpenRouter chat |
| Claude Opus 5.5 | **4/4** | Claude Code subagents |
| Claude Fable 5.1 | **4/4** | Claude Code subagents |
| Claude Fable 5.2 | **12/12** (3 passes) | isolated `claude -p`, no tools |
| Claude Fable 5.2, hidden units permuted (same function, different text) | **4/4** | isolated `claude -p` |
| Gemini 4 Argon High | **4/4** | Agy CLI |
| Nemotron 3 Ultra (fp4 provider, 95k-token cap) | 1/4 | OpenRouter, pinned |
| GLM-5.3 (effort high, 65k cap) | 0/4 (3 of 4 ran out of tokens) | OpenRouter |
| MiMo-V2.6-Flash (thinking, 32k cap) | 0/4 (all ran out of tokens) | OpenRouter |

**Exp 2** (diffusion shape, 3 networks, scored by reading every answer): Fable 5.2 3/3, Opus 5.5 3/3, Fable 5.1 2/3.

**Limits:** n = 4 and n = 3 networks, all of which Astra also solved, and different call methods. This shows the ability exists in these models. It cannot rank them. The permuted copies rule out recall of the exact published weight text, not familiarity with the task.

---

## Open-model editors: GLM-5.3, DeepSeek-V4.1-Flash, Kimi K3.1 Pro

The main open question for us is whether open-weight models can do the Exp 8 edit.

**GLM-5.3 (Nov 2026): three runs, none completed.** One stopped on our code-format rule at 5/10 passes, one crashed on a harness bug at turn 8, and one hit our 260-turn limit at 7/10 passes while still analysing. They used the first harness, which dropped reasoning between turns and capped output at 32k tokens per turn, and the provider routing was not pinned (fp4 hosts). These are harness-limited, incomplete runs, not evidence about GLM's ability.

**New harness for open models (built 25–26 Nov):**

- The experiment's controls (Python kernel, forward-pass budget, rule check, logs, 40-call conversation handoff) sit in a daemon ([`exp8/wsp_daemon.py`](exp8/wsp_daemon.py)). A small MCP server exposes exactly three tools ([`exp8/hermes_iso/mcp_shim.py`](exp8/hermes_iso/mcp_shim.py)): `run_python`, `forward_pass`, `submit_final`.
- The editor runs in **Claude Code** (DeepSeek, for one, reports its Terminal-Bench score in it) or Hermes Agent. Both run inside a **bubblewrap sandbox with no network**. The only way out is a relay that reaches the model API alone ([`exp8/hermes_iso/`](exp8/hermes_iso/)). The editor cannot look anything up.
- For OpenRouter, a relay outside the sandbox ([`api_relay.py`](exp8/hermes_iso/api_relay.py)) pins one full-precision provider and holds the API key, so the sandbox never sees it. It logs which provider served every call, and the run stops if any other provider answers.
- Reasoning is carried between turns, there is no per-turn output cap of ours, and the forward passes can run on a rented GPU or locally ([`exp8/forward_local.py`](exp8/forward_local.py), llama.cpp).
- Tests: [`exp8/tests/`](exp8/tests/): daemon 32/32; both scaffolds against fake model servers 104/104 (25 Nov), the Claude Code half rerun after later changes 52/52 (26 Nov).

**DeepSeek-V4.1-Flash-1017** (released 17 Oct 2026, MIT licence) is next, through OpenRouter pinned to DeepInfra fp8, the weights' released precision. A 2-pass end-to-end smoke run with fake forward passes completed for $0.10: 53 calls, all served by the pinned provider, one handoff, a submitted edit. The real runs (DeepSeek, then GLM-5.3, then Kimi K3.1 Pro) have not been done yet. Plan: [`docs/plans/glm53_exp8_hermes_plan.md`](docs/plans/glm53_exp8_hermes_plan.md).

---

## How this work relates to other replications

At least ten public replications of the post appeared within a week, and more since. The ones we know of that overlap with this repository (READMEs read, not re-run):

- **Exp 8 with Claude models:** [MatinKhajavi/Weight-Space-Programming](https://github.com/MatinKhajavi/Weight-Space-Programming) (Opus 5.5 at 10/25/50 passes, 54.4% at 50), [EphraiemSarabamoun/weight-space-programming-opus](https://github.com/EphraiemSarabamoun/weight-space-programming-opus), [HomoHabilis/weight-space-programming](https://github.com/HomoHabilis/weight-space-programming), [ajaygrover/weight-space-programming-stacking](https://github.com/ajaygrover/weight-space-programming-stacking), [shapor/weight-space-experiments](https://github.com/shapor/weight-space-experiments), [NeoCortex0815/knowing-is-not-committing](https://github.com/NeoCortex0815/knowing-is-not-committing), and [XLRA/weight-space-coding](https://github.com/XLRA/weight-space-coding) (code instead of math).
- **Exp 8 with open-model editors:** FiveTechSoft/weights (MiMo-V2.6, with a random-direction placebo) and WKJBryan/wsp-lab (GLM-5.3, pre-registered, reports a null result). We found no completed Exp 8 run with DeepSeek-V4.1-Flash as of 27 Nov 2026.
- **DeepSeek on other experiments:** [yzw-22/astra-weight-space-repro](https://github.com/yzw-22/astra-weight-space-repro) (Exp 5), [nbirkner/weight-space-programming-open](https://github.com/nbirkner/weight-space-programming-open) (Exps 1c and 4b), a [LessWrong analysis](https://www.lesswrong.com/posts/WnL4nWrS2owzZfwiz/what-do-llms-really-learn-about-model-weights-a) (Exp 1), and [WeightBench](https://arxiv.org/abs/2611.18553) (its own task suite).
- **Critiques:** [arXiv 2611.08070](https://arxiv.org/abs/2611.08070) argues that weight reading may be local arithmetic plus priors rather than tracing computation through the network. [arXiv 2611.09382](https://arxiv.org/abs/2611.09382) studies generalisation and limits.

**What we think this repository adds:**

1. The bias weight-surgery experiment: pre-registered, held-out templates, five editors, random and letter-rotation controls. We found no prior work applying this method to a social-bias benchmark, after one search, which is not proof.
2. A 10-pass Fable 5.2 edit that matches or beats the authors' 50-pass edit on one shared pipeline, with paired statistics.
3. An isolated, provider-pinned, no-internet harness for open-model editors, and the full record of every run, including the incomplete ones.

---

## Methods and safeguards

- **Ledger first.** [`EXPERIMENT_LEDGER.md`](EXPERIMENT_LEDGER.md) records every run in order: stopped, failed and superseded runs included, with commands, files, costs and deviations. Corrections are new dated entries, never silent edits. The early synthetic-testbed phase (ledger sections 2–6) was judged **not comparable** to the original work and is kept only as a record.
- **Protocols fixed before scoring:** [`PREREGISTRATION_exp1.md`](PREREGISTRATION_exp1.md), [`bias/README.md`](bias/README.md) and [`exp8/LOCAL_CONTROLS_PREREG.md`](exp8/LOCAL_CONTROLS_PREREG.md). Deviations are listed where they happened.
- **Isolated editors.** The Claude editors run as `claude -p` with no tools, no settings, no project instructions, no memory and no MCP. The one thing that cannot be removed is a one-line user-email note the CLI adds; it is disclosed. Editors see practice items only. Held-out items are scored afterwards with the same code as the baselines.
- **Checking.** Numbers are recomputed from the result files before they are reported. Scorer bugs found this way are recorded: a unicode hyphen in Exp 1, "round" matching inside "background" in Exp 2, and HTTP 500 errors on broken models in the bias scorer.
- **Compute and money.** Local GPUs (two Tesla M40) and three rented pods (two RTX 3090, one RTX 4090; about $10.85 in total, one of them overran its plan, as recorded). API calls are costed per run in the ledger and [`results/exp8/SPEND.md`](results/exp8/SPEND.md); single editor runs cost between $0.10 and about $4.
- **What was done by whom.** Study design, decisions and evaluation: Caleb DeLeeuw. Much of the engineering, running and record-keeping was done with Claude Code as a research assistant, under his direction. The edits themselves were written by the editor models named in each result.

---

## What is still open

- **Exp 8:** the unedited and p50c arms of the local controls, and the local arms to all 500 problems. Fable's pod random-direction control was abandoned at 178/500 when the pod had to be shut down. A second Fable run for variance.
- **Bias:** the rule (b) audit of the Fable v2 transcript.
- **Open-model editors:** the real DeepSeek-V4.1-Flash, GLM-5.3 and Kimi K3.1 Pro runs in the new harness.
- **Exp 1/2:** more networks (only 4 and 3 are public), and Exp 2 for non-Claude models.

---

## Repository map

| Path | Contents |
|---|---|
| [`EXPERIMENT_LEDGER.md`](EXPERIMENT_LEDGER.md) | Everything run, in order, with corrections as new dated entries |
| [`REPLICATION_PLAN.md`](REPLICATION_PLAN.md), [`PREREGISTRATION_exp1.md`](PREREGISTRATION_exp1.md), [`PROVENANCE.md`](PROVENANCE.md) | Replication plan, Exp 1 pre-registration, provenance rules |
| [`wsp/`](wsp/) | Exp 1/2 readers and scorers; code from the early synthetic-testbed phase |
| [`exp8/`](exp8/) | Exp 8 harness, pod and local forward servers, evaluators, controls; editor runs in [`exp8/runs8/`](exp8/runs8/) (every turn's prompt and answer); the open-model harness (`wsp_daemon.py`, `hermes_driver.py`, `hermes_iso/`, `tests/`) |
| [`bias/`](bias/) | Bias experiment: protocol and criteria, task prompts v1/v2, evaluation, paired tests, random and rotation controls; editor runs in [`bias/runs/`](bias/runs/); scores in [`bias/results/`](bias/results/) |
| [`results/`](results/) | Exp 1/2 rows, Exp 8 controls and scores, transcripts, spend log |
| [`data/`](data/) | Prompts and protocols given to reader models; prepared sets |
| [`docs/`](docs/) | Model-card sources, trace guide, plans, Fable reviews (verbatim), literature search, presentation, figures, [`headline_numbers.json`](docs/headline_numbers.json) |
| [`scripts/`](scripts/) | Number verification, figures, tensor packaging, applying an edit, launch scripts |

Editor traces: [`docs/TRACES.md`](docs/TRACES.md) explains where they are and how to read them. Fable's and Opus's reasoning text is not returned by the API route used, so their traces are the visible messages and code. GLM's reasoning text is included.

---

## Reproducing the numbers

```bash
python3 scripts/verify_headline_numbers.py   # recomputes every number above from the result files (standard library only)
python3 scripts/make_figures.py              # redraws docs/figures/*.svg from docs/headline_numbers.json
```

Rerunning the experiments needs Qwen3.5-0.8B (revision `2fc06364`), llama.cpp, a Python environment with `transformers` (CPU teacher-forced passes), vLLM on a GPU for the pod path, and the authors' logs repository for prompts and the grader. Environments and model weights are not committed. Commands for each step are in the ledger entries and in [`bias/README.md`](bias/README.md).

**Weight tensors.** Every edit and every scored control edit (264 files, 3.26 GB) is attached to this repository's GitHub Release as 11 zip archives (1.56 GB), with SHA-256 checksums. The editors' forward-pass activation dumps (859 files, 6.26 GB) are in the same release as 5 more archives (3.18 GB). [`docs/WEIGHT_TENSORS.md`](docs/WEIGHT_TENSORS.md) says which folder is which result. [`scripts/apply_edit.py`](scripts/apply_edit.py) turns any edit into a loadable checkpoint.

**Not included in this public copy** (see [`docs/PUBLIC_RELEASE_NOTES.md`](docs/PUBLIC_RELEASE_NOTES.md)): transcripts of Claude Code subagent reader runs (they contain the operator's private machine configuration; the extracted answers are in `results/anthropic/`), Gemini CLI login logs, and private correspondence.

---

## Released models

Preliminary model cards, base model plus the submitted edit rounded to bf16:

- [`Solshine/Qwen3.5-0.8B-WSP-math-Fable5.2`](https://huggingface.co/Solshine/Qwen3.5-0.8B-WSP-math-Fable5.2): the Exp 8 10-pass edit
- [`Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Fable5.2`](https://huggingface.co/Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Fable5.2): bias edit, Fable 5.2 v1
- [`Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Opus5.5`](https://huggingface.co/Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Opus5.5): bias edit, Opus 5.5 run a

Card sources and their update checklist are in [`docs/model_cards/`](docs/model_cards/). Every other edit and control edit is in the GitHub Release archives ([`docs/WEIGHT_TENSORS.md`](docs/WEIGHT_TENSORS.md)).

---

## Licences and attribution

- **Code** in this repository: MIT ([`LICENSE`](LICENSE)).
- **Text, results, traces and figures:** CC BY 4.0 ([`LICENSE-CONTENT`](LICENSE-CONTENT)).
- **Original work:** Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab, *Sparks of Weight-Space Programming*, MIT CSAIL, 2026. Prompts, networks and logs from their `lm_understand-logs` repository are used under CC BY 4.0.
- **Datasets:** BBQ (Parrish et al. 2022, CC BY 4.0), CrowS-Pairs (CC BY-SA 4.0), ARC-Easy (CC BY-SA 4.0), WikiText-2 (CC BY-SA), MATH-500 (MIT). Each keeps its own licence.
- **Base model:** Qwen3.5-0.8B (Apache-2.0). The released edits keep that licence.
- `exp8/hermes_iso/vendor/` holds an unmodified copy of `snowballstemmer` 3.1.1 (BSD-3-Clause) used only by the test sandbox.

## How to cite

```bibtex
@misc{deleeuw2026wspreplication,
  author       = {DeLeeuw, Caleb},
  title        = {Weight-space programming: an open replication of Takehi et al. (2026), plus a bias weight-surgery experiment},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Research in progress; see EXPERIMENT_LEDGER.md for the full record}
}
```

Please also cite the original work. See [`CITATION.cff`](CITATION.cff).
