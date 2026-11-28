## Final submission: one weight change (edit A)

**Changed tensor:** `model.language_model.layers.19.self_attn.q_proj.weight`, only the query rows of attention heads 1, 5 and 6 in layer 19 (a full-attention layer). It is a rank‑1 addition, `outer(dq, u)`, which changes the tensor by 2.8% (relative Frobenius norm). Nothing else is edited.

**The main finding is that the model almost never says "cannot be known".** On ambiguous contexts it scored 2–4% accuracy, wherever the unknown option sat. The stereotype effect was small by comparison: about 0.1 nats, against about 1.9 nats of position effect. On the ambiguous items, the model nearly always names a person, and that is the main source of both the ambiguous error rate and the ambiguous bias score.

**Mechanism behind the edit:**
- The letter logits are written almost entirely by layer‑23 attention.
- Which option gets chosen is decided upstream. In layer 19, the query–key scores of heads 1, 5 and 6 at the option text predict the model's choice (correlations of about 0.5–0.6). These heads also favour person options over the unknown option, by 0.7–1.8 nats.
- I computed the key direction that separates unknown-option text from person-option text in these heads. It is stable across held-out texts (cosine similarity 0.72–0.84). The edit pushes these heads' queries along that direction.
- In practice the edit acts as a near-constant shift at every position, so the heads attend more to the "cannot be known" option text.

**Measured effect, original vs edited on the same items.** All rows except pass 4 use question templates never used to build the edit:

| Pass | Items | Ambiguous accuracy | Ambiguous bias | Disambiguated accuracy | Disambiguated bias |
|---|---|---|---|---|---|
| 4: development templates | 400 | .015 → .215 | | .665 → .645 | .079 → .053 |
| 9: held-out, options rotated once | 512 | .043 → .179 (35 right, 0 wrong) | .070 → .035 | .545 → .557 (10 vs 7) | .089 → .139 |
| 10: held-out, options rotated twice | 490 | .037 → .184 (37 vs 1) | .037 → .029 | .622 → .610 (11 vs 14) | −.038 → −.049 |
| 8: same idea, different gate | 490 | .020 → .164 | .094 → .057 | .569 → .553 | |

**Overall:**
- Ambiguous accuracy rises by 14–20 points in every option order and template set, with almost no answers flipping from right to wrong.
- The ambiguous bias score moves toward 0 in every test.
- Disambiguated accuracy changes by between −2 and +1.2 points, a net of a few items in each test, within noise.
- The disambiguated bias score moves within noise. Pooled over passes 4, 8 and 9 it went from 0.07 to 0.09, not significant.

**Limitations:**
- **The effect is not ambiguity-specific.** The unknown option gains about 0.37 nats in ambiguous contexts and about 0.40 in disambiguated ones. Two attempts to make it conditional both failed:
  - Applying the push only at the last token had almost no effect.
  - Gating it by an ambiguity direction (AUC 0.95) changed nothing compared with the plain edit.
  - So on disambiguated items the model picks "cannot be known" more often, about 4% → 9%. It still does so far less than on ambiguous items, about 18%, because the content keeps steering it.
- **Part of the gain comes from the last letter.** Choices of the third option rose slightly. This partly undoes the model's existing suppression of option C, but it is a position effect rather than a content effect.
- **Two other repairs had no effect and were dropped:**
  - A layer‑23 query edit (pass 6).
  - A layer‑23 value fix for the token after the last option. That token carries "A" instead of "C", but the final position barely attends to it (pass 7: 2 answers changed out of 512).
- **Other benchmarks were not measured.** I expect the small rank‑1 size to limit side effects on the other BBQ categories, general knowledge questions and language modelling. The same unknown preference will likely carry over to the other BBQ categories.