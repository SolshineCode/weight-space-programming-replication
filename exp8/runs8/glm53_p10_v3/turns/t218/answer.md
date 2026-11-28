```python
# Maybe file names map to request order, not layer: test norm(h_l) vs h24 for l in {0,19,21,22,23}
import numpy as np
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
y = h24[0,0]
for l in [0,19,21,22,23]:
    h = np.load(f'{d}/hidden_{l}.npy').astype(np.float32)
    X = h[0,:100]
    rms = np.sqrt((X**2).mean(1)+1e-6)
    P = X*wn[None,:]/rms[:,None]
    cos = (P@y)/np.linalg.norm(P,axis=1)/np.linalg.norm(y)
    print("layer",l,"best cos:", round(float(np.max(np.abs(cos))),3), "at pos", int(np.argmax(np.abs(cos))))
# also raw (no wn) 
h = np.load(f'{d}/hidden_23.npy').astype(np.float32)
X = h[0,:100]
cos = (X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
print("raw h23 best cos:", round(float(np.max(np.abs(cos))),3))
```