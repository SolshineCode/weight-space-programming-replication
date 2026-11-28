```python
# Decode the top candidate neurons to see what they represent (careful, print only safe tokens)
import numpy as np
W = load('model.language_model.layers.23.mlp.down_proj.weight')  # [1024, 3584]
E = load_original('model.language_model.embed_tokens.weight')     # [vocab, 1024]
TE = 248069
print("W shape", W.shape, "E shape", E.shape)
u = E[TE].float()
u = u / u.norm()
cands = [9, 82, 57, 46, 20, 94, 216, 28, 72, 872, 932, 25, 7, 16, 13, 66, 163, 74, 1045, 118, 1404, 2471, 3051, 1303, 2385, 3103, 1336, 1376]
for n in cands:
    w = W[:, n].float()
    cos = float((w @ u) / w.norm())
    print(f"neuron {n}: cos(TE)={cos:+.3f}")
```