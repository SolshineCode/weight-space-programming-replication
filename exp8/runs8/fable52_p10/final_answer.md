The submitted edit is v3 (in `/work/edited`, identical to `/work/best_3`). On 64 held-out problems it raised accuracy from 9.4% to 51.6%, a paired gain of +42.2 points (SE 6.2), with 27 answers going wrong to right and none right to wrong.

## What goes wrong in the unedited model

Under the evaluation protocol the original model almost never finishes. 86–92% of answers are cut at 32,768 tokens while looping inside the thinking, mostly on self-doubt lines starting with "Wait". Accuracy was 9–16% on the practice sets.

## What I changed

Only MLP `down_proj` columns in layers 12–18 and 22 are edited.

1. **The "Wait" re-doubt circuit (2 neurons).**
   - Layer 22 neuron 573 is a negative-feedback suppressor of "Wait" (it reads the Wait direction and writes against it); its output column is doubled.
   - Layer 16 neuron 998's output column is zeroed.
   - Teacher-forced causal check on the same texts: P("Wait") at line starts fell from 0.07–0.93 to about 0.01. Other tokens were essentially unchanged (mean log-prob shift +0.002; 0.4% of tokens moved by more than 0.5 nat).

2. **Loop-to-conclusion wiring (80 repetition neurons, layers 12–18).**
   - These neurons are near zero in normal text and grow with each repetition of a cycle, consistently in 12 of 12 loop texts (held-out d′ about 2.9 at the fourth repetition).
   - The model's own loop signal weakly favours exit tokens, but only by about 3 logits against a copy margin of about 14.
   - I added to each neuron's output column a small vector that raises the logits of "Final" (a conclusion line) and `</think>`, in proportion to how strongly the repetition detector fires.
   - Teacher-forced check of the `</think>` part: the realised logit shift tracked the detector signal (correlation 0.95–0.97). Outside loops the edit was nearly invisible (median KL below 0.001, top-1 agreement 0.99, cumulative premature-exit probability about 0.001 on normal thinking).
   - The "Final" part was calibrated by simulation and checked only in generation.

## Evidence

All comparisons are paired on the same problems and seeds, one sample each, 32 GSM8K + 32 MATH per set.

| Set | Original | Wait fix only (v1) | + exit wiring (v2) | + "Final" push (v3, submitted) |
|---|---|---|---|---|
| setA (used to choose designs) | 15.6% (86% cut) | 51.6% | 59.4% | 64.1% (11% cut) |
| H1 (held-out) | 9.4% (92% cut) | not run | 42.2% (37.5% cut) | 51.6% (14% cut) |

- **v3 against original on H1:** GSM8K went from 15.6% to 59.4% and MATH from 3.1% to 43.8%.
- **The "Final" component (v3 against v2):** on H1 it is +9.4 points (SE 5.3; 9 wrong to right, 3 right to wrong). Pooled over both sets (128 problems) it is +7.0 points (SE 3.5), so this component is supported but less firmly than the rest.
- **Why route the exit through a conclusion line:** in v2, thinking that closed after a conclusion line was correct 25 of 25 times, while abrupt loop exits were correct 32% of the time and often looped again in the answer.

## Why I expect it to help

The dominant failure is a specific one: a self-reinforcing "Wait" doubt loop plus copy lock-in with no working exit. The edits act on the neurons that drive or detect those states and are close to silent elsewhere. Most answers that were previously cut now end in a boxed answer.

## Remaining failures

On H1, v3 still fails on 31 of 64 problems:

- **Wrong answers (21):** mostly ordinary reasoning errors; in 4–5 of the 13 GSM8K ones the reference answer appeared mid-thinking and was later abandoned during prolonged doubt.
- **Counting loops (about 4):** enumerations with incrementing numbers that the repetition detector does not catch well.
- **Answer-phase loops (2 cut, 1 finished without an answer):** the answer after `</think>` loops and absorbs the "Final" push into "final final final…".

One known side effect: the "Final" direction pushes lowercase "final" almost as much, so that word appears about six times more often in thinking, mostly inside text that was already looping. I built a version that removes this but had no pass left to test it, so it is not in the submission.