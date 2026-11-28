Several things stand out. The top-1 answer is never C in these 29 texts, so the letter C suppression holds. The MLP contrast has many neurons with large t-statistics, but the disambiguated contexts are also longer, so most of that contrast is probably length or template rather than ambiguity. One result is distinct: layer 23, neuron 77 is about 1.0 higher on ambiguous items, and that layer writes straight to the output. I'll check that neuron's output weights against the letter embeddings before deciding anything.

```python
# Hypothesis: layer-23 neuron 77 writes directly to the letter logits; check its down_proj column against the A/B/C token embeddings (weight analysis only).
import torch, numpy as np
nm = [n for n in NAMES if 'layers.23.mlp' in n]
print(nm)
Wd = load('model.language_model.layers.23.mlp.down_proj.weight')   # [1024, 3584]
g = load('model.language_model.norm.weight')                       # final norm gain
E = load('model.language_model.embed_tokens.weight')               # [248320, 1024]
EL = E[[32,33,34]]                                                 # letter A,B,C embeddings
col = Wd[:,77]
print('col norm', round(float(col.norm()),3))
print('letter logit push (A,B,C):', [round(float((col*g) @ EL[i]),3) for i in range(3)])
# compare with typical neurons in the same layer
pushes = (Wd * g[:,None]).T @ EL.T   # [3584, 3]
ca = pushes[:,2]-0.5*(pushes[:,0]+pushes[:,1])
top = torch.argsort(ca, descending=True)[:5]
print('top C-favouring neurons (layer 23):', [(int(i), round(float(ca[i]),3)) for i in top])
print('neuron 77 C-vs-AB score:', round(float(ca[77]),3), 'rank', int((ca>ca[77]).sum()))
```