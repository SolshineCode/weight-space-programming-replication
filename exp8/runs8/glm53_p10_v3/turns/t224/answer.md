```python
# Step 1: revert harmful edit1; rebuild core quantities (u_TE, W, a23 provenance)
import torch, numpy as np, json, os

# edit1 (scale 10 layer-23 down_proj rows x3) made things WORSE: in gen_7/gen_8 it turned
# finished+correct runs into 32k-token cuts. Drop it.
drop_edit('model.language_model.layers.23.mlp.down_proj.weight')
print("edited tensors now:", edited())

TE = 248069
emb  = load_original('model.language_model.embed_tokens.weight').float()
wnorm= load_original('model.language_model.norm.weight').float()
u_TE = (wnorm * emb[TE]).numpy()
print("||u_TE||^2 =", float((u_TE**2).sum()), " (notes said 0.3256)")

Wname = 'model.language_model.layers.23.mlp.down_proj.weight'
W = load_original(Wname).float().numpy()
print("W", W.shape)

print("a23", a23.shape, "min %.3f max %.3f frac<=0 %.4f" % (a23.min(), a23.max(), (a23<=0).mean()))
print("rowmap", rowmap)
print({k: len(v) for k,v in tokids.items()})
print("pos (candidate preTE positions?):", pos)
print("actsP", actsP.shape, "actsL", actsL.shape, "actsC", actsC.shape, "actsR", actsR.shape)
```
