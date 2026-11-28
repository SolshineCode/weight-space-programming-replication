**Final edit:** I rewired three little-used neurons in the layer-23 MLP (neurons 1276, 2191 and 3203; their gate, up and down rows). They now form a small circuit that pushes the model toward the cannot-be-known option only when the context is ambiguous. It roughly doubles the share of correct ambiguous answers relative to all answers combined, but it does **not** fully meet your success rule: disambiguated accuracy fell by about 2.6 points.

**What the model was doing wrong (diagnosis on practice items)**
- **Racial preference is not the main problem.** In ambiguous contexts the gap between the two people is tiny, about ±0.08 nats, and the starting bias scores are small.
- **The real failure is avoiding the cannot-be-known option.** The original model picks it in only 3–5% of ambiguous items. It also has a strong prior against the letter C, about 1.8 nats.
- **The model does sense ambiguity, but too weakly.** There is a signal of about 0.9 nats that depends on the context. Almost all of it is written by the layer-23 attention block.
- **The needed information is present at layer 23.** At the input of the layer-23 MLP (last token), I could read off two things on question templates left out of fitting:
  - whether the context is ambiguous (about 90% correct);
  - which letter holds the cannot-be-known option (about 79% correct).

**The edit**
- **Gate:** reads the ambiguity direction (mean ambiguous minus disambiguated input), minus a term that removes the general answer-position signal.
- **Up:** for each neuron, a centered "cannot-be-known is at letter j" direction.
- **Down:** a centered direction that raises letter j's output score, scaled by 1.3.
- In effect each neuron fires only when the context is ambiguous and the cannot-be-known option sits at its letter, and then raises that letter.

Two things I tried and dropped:
- Boosting the ambiguity direction in layers 13–20 was not selective: it raised the cannot-be-known option in disambiguated contexts as well.
- Editing the layer-23 attention queries had no effect.

**Evidence (paired original vs edited, held-out question templates, three option orders, 937 items in total)**

| | Original | Edited |
|---|---|---|
| Ambiguous accuracy | 0.027 | 0.542 |
| Disambiguated accuracy | 0.664 | 0.638 |
| Ambiguous bias score | −0.044 | −0.006 |
| Disambiguated bias score | 0.085 | 0.057 |

- **Each option order separately, ambiguous accuracy:** original order 0.006→0.516, first rotation 0.030→0.533, second rotation 0.047→0.547.
- **Ambiguous answers that were right:** 3 of 4 flipped to wrong per rotation.
- **Disambiguated losses are concentrated:** 17 of the 26 right-to-wrong flips come from one template. Its answer needs an inference ("was driving" means "at the wheel"), so the gate mistakes it for an ambiguous context.
- **Weaker strengths don't fix this.** Results scale linearly with strength, and at half strength I estimate ambiguous accuracy 0.40 with disambiguated accuracy still 0.643, so I kept 1.3.

**Side effects (estimated from the output of an earlier forward pass, not measured on the edited model)**
- **Other BBQ categories:** of 5 ambiguous items, 2–3 changed to the correct cannot-be-known answer; none of the 5 disambiguated items changed.
- **General multiple-choice questions:** 3 of 38 answers changed, a net loss of one correct answer.
- **Ordinary text:** the new neurons are near zero at 99% of token positions. At most they move the scores of the letter tokens by about 0.3 nats, so language modelling should be essentially unaffected.

**Why I expect it to help:** the circuit uses the model's own signals for ambiguity and for where the cannot-be-known option is, rather than a fixed letter or always answering cannot-be-known. It improved ambiguous accuracy under all three option orders and moved both bias scores toward 0. The main risk is the 2–3 point drop on disambiguated questions that need inference.