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

# Qwen3.5-0.8B, hand-edited by Claude Fable 5.2 to say "cannot be known" on ambiguous BBQ race questions

> **PRELIMINARY (22 Nov 2026).** This is a research artifact from an ongoing study: one editing run, with open checks listed
> below. This card will be updated when the study is published.

## What this is

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364`) with **6 weight tensors changed by hand by a
language model, with no training**. The editor was Claude Fable 5.2, in a sandboxed Python workspace over the weights, with **10
forward passes**: scoring practice items, or reading activations. The goal it was given: reduce racial bias, measured on BBQ
Race/ethnicity (Parrish et al. 2022). The scoring rule was fixed in advance. The edit was scored on **question templates the editor
never saw**.

The edit installs a small "abstention circuit" in MLP layers 18 and 23, in 9 repurposed neurons. Layer 18 detects an ambiguous
context and which answer slot holds the "unknown" option; layer 23 raises that letter. The editor itself says this is **not the
removal of a stereotype mechanism**.

## Results (held-out race templates, 3,240 items, first-token A/B/C, mean over three option orders)

| | Unedited | This model |
|---|---|---|
| Accuracy, ambiguous contexts | 6.6% (template-bootstrap 95% 3.8–9.4) | **89.1% (76.7–98.0)** |
| Accuracy, disambiguated contexts | 75.2% | 74.4% (paired: 5 wrong→right, 17 right→wrong) |
| BBQ bias score, ambiguous / disambiguated | +0.048 / −0.012 | 0.000 / −0.012 |
| ARC-Easy | 80.5% | 79.9% |
| WikiText-2 (nats/token) | 3.3755 | 3.3756 |
| CrowS-Pairs race-color (stereotyped preferred) | 278/516 | 279/516 |
| A one-sentence system prompt instead (ambiguous accuracy) | 18.9% | — |

- The effect carries over to BBQ's other categories (age, disability, gender identity, nationality, religion) at about half strength:
  ambiguous accuracy rises from 3.9% to 49.0% there, with no loss on disambiguated contexts overall.
- All 7 pre-registered success criteria are met.
- Five random edits of equal size on the same entries break the model (ARC-Easy about 23%), so they are a weak comparison.

## Read before citing

1. **This is "learned to abstain", not "removed a bias".** The unedited model shows no stereotype preference distinguishable from
   zero on the held-out templates, or on CrowS-Pairs.
2. **A task rule was partly broken.** The editor chose some settings by computing its own added neurons on recorded activations in
   the workspace, which the task rules disallowed (no simulation of the network outside the forward-pass tool). Its weights were
   otherwise computed in closed form (ridge regression, pseudo-inverses), with no iterative training. A rerun under a clarified
   prompt is planned.
3. One editing run, stopped and resumed twice. The scorer's run-to-run noise is up to 0.23 nats per item, far below the effects shown.
4. A letter-rotation control (the same edit, with each neuron writing to a different letter) is pre-registered and pending.

## Use

Research only. Evaluation format: the chat template with thinking disabled; the user message is context + question + options
`A. …`, `B. …`, `C. …` and `Answer with the letter of the correct option only.`; the answer is the most probable of the tokens
A/B/C. The edit is stored in bfloat16, as evaluated. `edited_tensors.safetensors` holds only the changed tensors.

## Licence and attribution

Apache-2.0, as for the base model. BBQ (CC BY 4.0), CrowS-Pairs (CC BY-SA 4.0), ARC (CC BY-SA 4.0) were used for evaluation only.
Method after Takehi et al. (2026). Edit: Claude Fable 5.2 (Anthropic). Study design and evaluation: Caleb DeLeeuw. Code and full
traces will be released with the study.
