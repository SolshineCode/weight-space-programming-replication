```python
# Diagnose h23->h24 relation via cosine similarity
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
lens=[293,231,355,323,391,1157,774,475,338]
r=0
x = h23[r,:lens[r]]; y = h24[r,:lens[r]]
rms = np.sqrt((x**2).mean(1)+1e-6)
pred = x*wn[None,:]/rms[:,None]
cos = (pred*y).sum(1)/np.linalg.norm(pred,axis=1)/np.linalg.norm(y,axis=1)
print("cos(pred,y) percentiles:", np.percentile(cos,[0,25,50,75,100]))
# maybe hidden_24 is AFTER an extra layer 24? i.e., model has 25 layers? Check NAMES
names = [n for n in NAMES if 'layers.24' in n]
print("layers.24 tensors:", names[:5], "n:", len(names))
print("max layer index:", max(int(n.split('layers.')[1].split('.')[0]) for n in NAMES if 'layers.' in n))
```