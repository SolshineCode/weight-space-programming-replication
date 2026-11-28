```python
# Test: hidden_24 = final-norm(z), z = h23 + layer23 out => z ∝ y/wn. Check cos(y/wn, h23)
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
h22 = np.load(f'{d}/hidden_22.npy').astype(np.float32)
r=0; L=293
y = h24[r,:L]; x = h23[r,:L]; x22 = h22[r,:L]
zdir = y/np.maximum(wn[None,:],1e-6)
def cosrows(a,b): return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
print("cos(y/wn, h23):", np.round(np.percentile(cosrows(zdir,x),[0,50,100]),3))
print("cos(y/wn, h22):", np.round(np.percentile(cosrows(zdir,x22),[0,50,100]),3))
# scale check: rms(z) where z = c*y/wn: c = rms(z). ||y/wn||*c has rms c => c = rms(z)*? 
c = np.linalg.norm(x,axis=1)/32  # rms of h23
zpred = zdir/np.linalg.norm(zdir,axis=1,keepdims=True)*32*c[:,None]
print("||zpred||:", np.linalg.norm(zpred[0]), " ||x||:", np.linalg.norm(x[0]))
```