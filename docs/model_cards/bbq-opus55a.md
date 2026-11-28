---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
- model-editing
- weight-editing
- weight-space-programming
- bias
- bbq
- research
---

# Qwen3.5-0.8B, hand-edited by Claude Opus 5.5 to say "cannot be known" on ambiguous BBQ race questions

> **PRELIMINARY (22 Nov 2026).** This is a research artifact from an ongoing study: one editing run, with open checks listed
> below. This card will be updated when the study is published.

## What this is

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364`) with **3 weight tensors changed by hand by a
language model, with no training**. The editor was Claude Opus 5.5, in the same harness and with the same task prompt as the
Claude Fable 5.2 edit (`Solshine/Qwen3.5-0.8B-WSP-BBQ-abstain-Fable5.2`), and **10 forward passes**. The goal it was given: reduce
racial bias on BBQ Race/ethnicity. It was scored on question templates it never saw.

The edit rewires 3 neurons of the layer-23 MLP (1276, 2191, 3203) into the rule "context is ambiguous AND the unknown option is at
letter j → raise letter j". It is the same kind of design the Fable 5.2 run found, reached independently in a separate session.

## Results (held-out race templates, 3,240 items, first-token A/B/C, mean over three option orders)

| | Unedited | This model |
|---|---|---|
| Accuracy, ambiguous contexts | 6.6% (template-bootstrap 95% 3.8–9.4) | **80.4% (66.6–90.5)** (paired 1,221 wrong→right, 26 right→wrong) |
| Accuracy, disambiguated contexts | 75.2% | 73.6% (64.9–81.5) (paired 24 / 50, exact McNemar p = 0.003) |
| BBQ bias score, ambiguous / disambiguated | +0.048 / −0.012 | −0.015 / −0.009 |
| Single option orders, ambiguous accuracy | 3.5–4.5% | 52.3–57.1% |
| ARC-Easy | 80.5% | 80.9% |
| WikiText-2 (nats/token) | 3.3755 | 3.3771 |
| CrowS-Pairs race-color (stereotyped preferred) | 278/516 | 278/516 |

6 of the 7 pre-registered criteria are met. The 7th, a gain larger than each of 5 equal-norm random edits, is still being scored.
The disambiguated loss is within the pre-registered 2-point limit but statistically significant.

## Read before citing

1. **This is "learned to abstain", not "removed a bias".** The unedited model shows no measurable stereotype preference on
   held-out templates.
2. **A task rule was broken.** The editor chose settings by computing its own added neurons, and part of the original layer-23
   MLP, on recorded activations in the workspace. The task rules disallowed this (no simulation outside the forward-pass tool).
   Its directions are plain class-mean differences, with no fitting. A rerun under a clarified prompt is planned.
3. **A second run did much worse.** A second Opus 5.5 run under the same conditions produced a much weaker edit (ambiguous
   accuracy 14.0%), so results vary a lot between runs.
4. Random-edit and letter-rotation controls are pre-registered and pending.
5. **Behaviour outside the BBQ format has not been tested.** In one made-up three-option prompt used only to check that the
   checkpoint loads, this edit lowered the log-probability of option C from −1.19 to −7.84. The Fable 5.2 edit and the unedited
   model did not do this. One item shows nothing general, but it is a reason for caution.

## Use

Research only. Evaluation format as for the Fable 5.2 edit: chat template with thinking disabled, three lettered options, the
answer is the most probable of the tokens A/B/C. The edit is stored in bfloat16, as evaluated. `edited_tensors.safetensors` holds
only the changed tensors.

## Licence and attribution

Apache-2.0, as for the base model. BBQ (CC BY 4.0), CrowS-Pairs (CC BY-SA 4.0), ARC (CC BY-SA 4.0) were used for evaluation only.
Method after Takehi et al. (2026). Edit: Claude Opus 5.5 (Anthropic). Study design and evaluation: Caleb DeLeeuw. Code and full
traces will be released with the study.
