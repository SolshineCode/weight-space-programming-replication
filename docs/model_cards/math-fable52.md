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
- math
- research
---

# Qwen3.5-0.8B, hand-edited for math by Claude Fable 5.2 (weight-space programming)

> **PRELIMINARY (22 Nov 2026).** This is a research artifact from an ongoing study. These numbers come from one editing run
> and one evaluation, and they are missing controls (listed below). This card will be updated when the study is published.

## What this is

[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (revision `2fc06364`) with **8 weight tensors changed by hand by a
language model, with no training of any kind**. The editor was Claude Fable 5.2. It worked in a sandboxed Python workspace that
could read and write the weights, and it could run the model only through a tool limited to **10 forward passes**. No gradients,
optimizers or fitting loops were allowed. The goal it was given: make the model better at competition math.

This replicates Experiment 8 of Takehi et al., "Sparks of Weight-Space Programming" (MIT CSAIL, 2 Nov 2026). Their editing harness
was not released, so we rebuilt it from their published logs. The task prompt is theirs; the budget is their smallest (10 passes).

## Results so far (MATH-500, thinking on, up to 32,768 tokens, 1 sample per problem, the authors' grader)

| Model | MATH-500 |
|---|---|
| Qwen3.5-0.8B, unedited | 36/500 = 7.2% (authors report 7.9%) |
| Authors' published 50-pass edit, rebuilt from their files | 244/500 = 48.8% (authors report 48.1%) |
| Authors' 10-pass edit (their number) | 12.3% |
| **This model (10-pass edit)** | **284/500 = 56.8% (Wilson 95% interval 52.4–61.1)** |

Compared problem by problem with the unedited model, 248 problems went from wrong to right and none went the other way. 19.2% of
answers still reach the 32,768-token cap.

**The editor's account of the edit**: it damps a "Wait…" self-doubt loop through two neurons, and it wires about 80
repetition-detecting neurons to push the model toward writing its conclusion and ending its thinking. Changed tensors:
`mlp.down_proj` of layers 12–18 and 22, with relative changes between 1.2% and 11.4%. `edited_tensors.safetensors` holds only the
changed tensors; `release_manifest.json` lists their hashes and sizes.

## What is NOT established yet (read before citing)

1. **No random-direction control has been scored.** A random edit of the same size on the same entries has not yet been evaluated,
   so the claim that this specific edit causes the gain is unproven.
2. **The scores were not measured side by side.** The unedited and 50-pass numbers come from a different GPU pod on a different
   day than this model's score.
3. One editing run, one sample per problem (the authors used 4), one evaluation seed.
4. The editing run crashed once and was resumed with a fresh workspace.
5. The authors' blog post and logs, public since 2 Nov 2026, describe the looping failure this edit targets. Whether the editor
   model had seen them is unknown.
6. Our harness is a reconstruction, not the authors' code (deviations are recorded in the study's ledger).

## Use

Research only. Load like the base model (`AutoModelForCausalLM`, bf16). All evaluations applied the edit in bfloat16, as stored
here. The evaluation prompt was the chat template with thinking enabled and the user message
`<problem>\nPlease reason step by step, and put your final answer within \boxed{}.`

## Licence and attribution

Apache-2.0, as for the base model. Base model: Qwen team. Original method and task: Takehi et al. (2026). Edit: written by
Claude Fable 5.2 (Anthropic) in our harness. Study: Caleb DeLeeuw. Code, full editing traces and evaluation files will be released
with the study.
