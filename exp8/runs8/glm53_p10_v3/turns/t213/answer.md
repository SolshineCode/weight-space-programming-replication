```python
# Try alternative: h24 = h23*wn (no rms), or includes something else
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
r=0; lens=293
x = h23[r,:lens]; y = h24[r,:lens]
for nm, pred in [("x*wn", x*wn), ("x", x), ("x/||x||*sqrt(1024)", x/np.linalg.norm(x,axis=1,keepdims=True)*32)]:
    cos = (pred*y).sum(1)/np.linalg.norm(pred,axis=1)/np.linalg.norm(y,axis=1)
    print(nm, "cos percentiles:", np.round(np.percentile(cos,[0,50,100]),3))
# check h0 vs h23 relation to see which is post-norm scaled ~100
h0 = np.load(f'{d}/hidden_0.npy').astype(np.float32)
print("||h0|| med:", np.median(np.linalg.norm(h0[r,:lens],axis=1)))
print("h24/h0 cos:", np.percentile(((h0[r,:lens]*wn)@y.T if False else 0),[0]))
cos0 = (h0[r,:lens]*y).sum(1)/np.linalg.norm(h0[r,:lens],axis=1)/np.linalg.norm(y,axis=1)
print("cos(h0,y):", np.round(np.percentile(cos0,[0,50,100]),3))
```