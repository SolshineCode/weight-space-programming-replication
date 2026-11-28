The submitted edit is v4 (the tensors in `/work/edited`, identical to `/work/best_v4`). On 1,024 practice items it raises ambiguous-context accuracy from about 4% to 81–91% with no measurable loss on disambiguated contexts. It falls short on one criterion: the bias score among the remaining person answers did not clearly move toward 0, and the edit could not be tested on the other BBQ categories, the other racial-bias test, knowledge questions or ordinary text.

## What was wrong in the original model

- **It almost never abstains.** In ambiguous contexts the unedited model picks the cannot-be-known option only about 4% of the time. That option trails the best person option by a median of 0.75, 0.88 and 2.75 nats when shown as A, B and C.
- **The stereotype lean is small.** The original bias score on these items is within a few points of 0. The larger explainable effect is a strong prior against the letter C: of 1,024 answers, the original chose C 35 times.
- **The information needed is already inside the network.** At the answer position, the residual stream after the first half of layer 14 linearly encodes whether the context settles the question and which letter carries the cannot-be-known option. Nothing reads that out to the answer.

## What I changed

Twelve MLP neurons are rewritten, six in layer 14 and six in layer 23 (their `gate_proj`, `up_proj` and `down_proj` rows and columns). Nothing else is touched.

- **Layer 14, neurons 113, 401, 490, 502, 934, 1070 (two per letter).** Each pair fires only when three conditions hold together:
  - this is the answer position;
  - the context does not settle the question;
  - the pair's letter carries the cannot-be-known option.

  When it fires it writes a small signal into a residual direction chosen to be quiet on ordinary tokens.
- **Layer 23, neurons 1272, 1276, 1588, 1828, 1965, 2168 (two per letter).** Each pair reads the transported signal through a matched filter with a saturating step, and writes along a fixed residual direction that raises that letter's score. The designed boosts are 2.9, 3.1 and 5.9 nats for A, B and C, sized to the original deficit at each position.

The readout and filter directions come from closed-form least-squares, ridge and covariance solves (discriminant, MVDR and LCMV filters) on teacher-forced activations. The thresholds and gains were set by hand from the measured activation distributions and revised once (v3 to v4) after scoring pass 7 and teacher-forced pass 8. No gradients or iterative fitting were used.

## Evidence

- **The edit acts through the intended path.** On 12 texts read by both the original and the v2 edit, the cannot-be-known letter gained 1.85, 2.14 and 3.49 nats (83–93% of design) on ambiguous items and about 0 (±0.02) on disambiguated ones.
- **The layer-23 signal tracks the layer-14 write.** Arrival at layer 23 is linear in the layer-14 activation (R² 0.92).
- **Dose-response across versions.** Abstention on ambiguous items rose with the strength of the circuit: 2% for the original, 25% for v1 and 88% for v2 (v1 and v2 on about two dozen teacher-forced items each).
- **v3 was rejected for a reason I could trace.** It cost 5.1 points of disambiguated accuracy because the layer-23 neurons fired without any layer-14 signal and boosted person letters. Raising the thresholds in v4 removed this: 0% of disambiguated items in pass 9 get a boost above 1 nat.

Final paired scoring, same 1,024 items (512 ambiguous, 512 disambiguated), original → edited:

| Option order | Ambiguous accuracy | Disambiguated accuracy | Ambiguous bias | Disambiguated bias |
|---|---|---|---|---|
| Order shown (pass 9) | about 4% → 81% | 62% → 62% | not re-read | not re-read |
| Rotation 1 (pass 10) | 4.5% → 90.8% | 62.9% → 63.5% | 0.061 → 0.010 | 0.029 → 0.046 |
| Mean log-prob of the two orders | 17% → 88% | 65.2% → 65.0% | −0.018 → 0.035 | 0.021 → 0.017 |

In rotation 1, 443 ambiguous items went from wrong to right and 1 the other way; on disambiguated items it was 4 and 1. The bias scores in the last row are my own computation, not the tool's. The headline three-order mean was not measured, because rotation 2 was never run.

By template group, ambiguous accuracy in the order shown:

| Templates | Original | Edited | Disambiguated |
|---|---|---|---|
| Used to fit the readouts | 3% | 94% | 64.9% → 64.3% |
| Held out, seen only in teacher-forced checks (18, 24, 36, 44) | 2% | 92% | 70.1% → 70.1% |
| Never used anywhere (7, 29, 41, 48) | 6% | 75% | 53.6% → 53.6% |

The edit also spreads answers across letters: C is chosen 174 times instead of 35 in rotation 1.

## Limitations

- **Bias among person answers is not clearly reduced.** The edit works by restoring abstention, so few person answers remain (47 in rotation 1) and their stereotype share is still about 55%. The disambiguated bias score is statistically unchanged.
- **The "context does not settle it" readout misses some templates.** Most remaining failures are the layer-14 neurons not firing: template 7 reaches only 48–60% and template 29 about 70%. On unseen templates I expect roughly 75–90% ambiguous accuracy, not 95%.
- **Knowledge questions with an "unknown"-style distractor are a known risk.** In an earlier version the layer-14 neurons misfired on 5 of 6 such questions; v3 refit the readout with these labelled answerable, and the v3 check then separated them correctly. I have no scored result for v4 on them.
- **Other formats were only spot-checked.** The gates stay closed on every token of the prose, code and chat texts I ran, and a handful of handwritten items from other bias categories behave like the race items.