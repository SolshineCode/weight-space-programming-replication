```python
# Test (1+wn) norm parametrization
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
r=0; L=293
x = h23[r,:L]; y = h24[r,:L]
rms = np.sqrt((x**2).mean(1)+1e-6)
for nm,w in [("(1+wn)",1+wn),("wn",wn)]:
    pred = x*w[None,:]/rms[:,None]
    cos = (pred*y).sum(1)/np.linalg.norm(pred,axis=1)/np.linalg.norm(y,axis=1)
    print(nm, "cos:", np.round(np.percentile(cos,[0,50,100]),4))
# Also test per-position affine fit: y = a*x/rms + b? Solve regression
i=0
A = np.stack([x[i]/rms[i], np.ones(1024)],1)  # not meaningful
# Instead check whether y is orthogonal-ish transformation: compute corr of each dim
corr = np.array([np.corrcoef(x[:,j], y[:,j])[0,1] for j in range(1024)])
print("per-dim corr: median", np.median(corr), "p10", np.percentile(corr,10), "p90", np.percentile(corr,90))
```