# notes
- Baseline (score_1, 465 items): ambig acc 1.4% (never picks unknown; picks A/B; target-pick 50% => bias score ~0 already), disambig acc 63%.
- Letter prior: C strongly disfavored. disambig label=2 acc 14% vs 87% for labels 0/1. Unknown at A -> picks B; at B -> picks A.
- Answer letter decided in last layers: logit lens uninformative until layer 24; C-vs-AB logit contribution: layer idx23 (last, full-attn) attn part -1.27 avg, MLP ~+0.16. Last-pos hidden carries no correct-letter info before layer 23 (probes).
- Amb vs disamb is linearly decodable at last token (97%+) from layer 6 on.
- fwd_3: 60 texts last-pos hiddens all layers (+mlp_act). fwd_5: 19 texts all positions hidden 12,20,22,23 (texts in tf2.json first 19/20).
- forward 'texts' must be inlined (texts_file refused). Used 3 forward passes (2 score? 1 tf) ->7 left after fwd_5.
- No edits yet.

- Tried amb-feature amplification (neuron 449 layer20, f=3): ambig acc 1.4->12.6 but disambig 60->57, effect is letter-shift (C down), not content. Dropped.
- Layer-23 head OV analysis: heads 1,5 copy letter A strongly, weak for C; letter C poorly copied.
- Sim on score_1 logprobs: adding delta to C logprob: d=2 -> disambig 76%, ambig 3.6%; d=2.5 -> 73%/12%; d=3 -> 67%/22%.
- Now testing: layer23 mlp neuron 7 (near-constant act 3.13) down col += a*w, w=nW*(E_C-(E_A+E_B)/2), D=2.5 logit shift.
