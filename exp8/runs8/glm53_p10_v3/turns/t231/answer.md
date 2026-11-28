```python
# Goal: identify fwd rows, validate TE-logit formula locally, and size candidate layer-23 edits
import numpy as np, json, os
print("== cut_analysis.json ==")
print(open('/work/cut_analysis.json').read()[:1000])

emb = load_original('model.language_model.embed_tokens.weight').float().numpy()
wn  = load_original('model.language_model.norm.weight').float().numpy()
TE = 248069; NL = 198
e = wn * emb[TE]                        # TE logit readout vector
en2 = float((e*e).sum())
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').float().numpy()
w_e = W.T @ e                          # (3584,) L23-MLP TE-write vector
print(f"en2={en2:.4f} ||w_e||^2={float((w_e*w_e).sum()):.4f}")

metas = {}
for d in ['fwd_11','fwd_12']:
    try: metas[d] = json.load(open(f'/work/{d}/meta.json'))
    except Exception as ex: print(d,'ERR',ex)
for d,m in metas.items():
    txs = m.get('texts') if isinstance(m,dict) else None
    if txs is None: print(d,'no texts'); continue
    lens=[len(tok.encode(t).ids) for t in txs]
    print(d,'n_texts',len(txs),'token lens',lens)
```
