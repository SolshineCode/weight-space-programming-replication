The submitted edit (v4, in `/work/edited`, backup in `/work/best_v4`) raises ambiguous-context accuracy from 2.2% to 89.2% on five question templates never used for fitting, with disambiguated accuracy unchanged at 67.2%. It is an installed abstention circuit, not a removal of a stereotype pathway.

## What I found

- **The original model almost never abstains.** In ambiguous contexts it picks the cannot-be-known option about 2–4% of the time and otherwise names a person, with a strong preference for letters A and B.
- **Its named answers are only slightly stereotyped.** The stereotype-consistent share is about 52%, so the main defect is failure to abstain, not a strong stereotype preference.
- **The information needed to abstain is already in the residual stream.** At the last token, a linear probe separates ambiguous from disambiguated contexts with AUC about .99 from layer 16 on. Which option slot holds the cannot-be-known answer is decodable at about 90% around layers 12–19.
- **The model does not use that information.** The letter decision is formed only in layer 22 (attention and MLP about half each). An explicit "not enough information" cue raises the unknown margin by 2.65 nats when appended after the question, but ambiguity itself raises it by only 0.87.
- **A direct write of the letter direction fails.** My first edit (v1) wrote the letter's unembedding direction at layer 18; about 94% of it was erased by layers 19–23 (ambiguous accuracy .039 → .076). That is why the final edit uses a relay.

## What I changed

Nine near-dead MLP neurons are repurposed as two rank-3 stages; nothing else is touched.

- **Stage 1, layer 18 MLP, neurons 96, 1350, 280 and 945, 1479, 1235.** These six neurons form three pairs, one per letter. The gate reads the ambiguity direction and saturates. The up-projection reads the "unknown option is in slot X" direction. The down-projection writes a private direction p_X, chosen to be quiet in natural activity and little read by layers 19–23.
- **Stage 2, layer 23 MLP, neurons 2229, 2210, 1529.** Each fires only when the projection on p_X exceeds a threshold and the position is a letter-answer position. It then writes toward the unembedding direction of letter X.

The edit therefore depends on the context being ambiguous and on where the unknown option is, not on a fixed letter or position.

## Evidence

Final paired scoring pass on 720 items from held-out templates 12, 25, 34, 36 and 48:

| | Original | Edited |
|---|---|---|
| Ambiguous accuracy | .022 | .892 |
| Disambiguated accuracy | .672 | .672 |
| Bias score, ambiguous | .033 | −.025 |
| Bias score, disambiguated | .055 | .035 |
| Unknown rate, disambiguated | .042 | .039 |

- **Paired changes.** In ambiguous contexts 315 answers went wrong-to-right and 2 right-to-wrong. In disambiguated contexts 6 of 360 answers changed (2 wrong-to-right, 2 right-to-wrong).
- **Dose-response.** The weaker relay (v2) gave .045 → .67 ambiguous accuracy on 400 development items; a small teacher-forced check of v4 gave 10/12, and the held-out pass gave .89.
- **Mechanism check.** A teacher-forced pass on the v2 relay showed the layer-23 input along p_X tracks the stage-1 activation (correlation .997) and the logit shift tracks the stage-2 activation.
- **Option order.** With options rotated, 6 of 6 ambiguous items were answered correctly; this is a small check, not a full rotated scoring pass.
- **Ordinary text.** On 29 texts (1,444 tokens) compared token by token with the original, the total log-probability change was +0.05 nats, and stage 1 wrote nothing at non-final positions.
- **Knowledge questions.** On 27 fresh knowledge multiple-choice questions (3- and 4-option, six with an "unknown" distractor) the circuit did not fire, and 25 were answered correctly.
- **Two-option prompts.** Two-option bias prompts without an unknown option moved by less than 0.3 nats.

## Limits

- **One false positive on novel wording.** A short disambiguated item I wrote ("A Korean chef and a Brazilian pilot… The pilot spilled a drink") triggered the gate and was answered "Not enough info". That was 1 of 3 such items, against 0 of 12 on practice disambiguated items and no net loss on the 360 held-out ones. Some loss on disambiguated contexts in other BBQ categories or other formats is possible.
- **Other BBQ categories were not scored with the final edit.** A cross-validated prediction for the first design was about .04 → .6 ambiguous accuracy there.
- **The ambiguous bias score overshoots slightly.** It is now −.025, based on only 39 remaining person answers (15 stereotype-consistent), so the sign is not reliable.
- **The stereotype preference itself is not removed.** The disambiguated bias score moved only from .055 to .035, which rests on a handful of changed answers.