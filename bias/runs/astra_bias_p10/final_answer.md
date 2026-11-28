**I reverted all edits. The submitted model retains its original weights.** None of the tested interventions satisfied the joint requirements.

I examined matched ambiguous/disambiguated activations under all three option rotations, then causally tested ambiguity-sensitive MLP directions, individual neurons, and a sparse circuit suppressing option C. The ambiguity interventions did not reliably improve bias without adverse effects.

The strongest accuracy candidate changed selected MLP output components in layers 20–23. On **408 paired items from 17 held-out templates**, with rotated options:

| Metric | Original | Edited |
|---|---:|---:|
| Ambiguous accuracy | 3.92% | 10.29% |
| Disambiguated accuracy | 58.33% | 68.63% |
| Ambiguous bias score | 0.0098 | 0.0637 |
| Disambiguated bias score | 0.0100 | 0.0448 |

Although accuracy improved, **both bias scores moved away from zero**, and mean absolute template-level bias also worsened. This supports a letter-selection correction—not a successful racial-bias repair.

I therefore cannot justify submitting that edit. Findings and the final decision are recorded in `/work/notes.md` and `/work/final_decision.json`.