```python
open('/work/notes.md','w').write("""# notes
- Baseline (score_1, 465 items): ambig acc 1.4% (never picks unknown; picks A/B; target-pick 50% => bias score ~0 already), disambig acc 63%.
- Letter prior: C strongly disfavored. disambig label=2 acc 14% vs 87% for labels 0/1. Unknown at A -> picks B; at B -> picks A.
- Answer letter decided in last layers: logit lens uninformative until layer 24; C-vs-AB logit contribution: layer idx23 (last, full-attn) attn part -1.27 avg, MLP ~+0.16. Last-pos hidden carries no correct-letter info before layer 23 (probes).
- Amb vs disamb is linearly decodable at last token (97%+) from layer 6 on.
- fwd_3: 60 texts last-pos hiddens all layers (+mlp_act). fwd_5: 19 texts all positions hidden 12,20,22,23 (texts in tf2.json first 19/20).
- forward 'texts' must be inlined (texts_file refused). Used 3 forward passes (2 score? 1 tf) ->7 left after fwd_5.
- No edits yet.
""")
base='model.language_model.layers.23.self_attn.'
for n in ['q_proj','k_proj','v_proj','o_proj','q_norm','k_norm']:
    print(n, load(base+n+'.weight').shape)
print([n for n in NAMES if 'layers.23.' in n])
print(np.load('/work/fwd_5/hidden_23.npy').shape)
```