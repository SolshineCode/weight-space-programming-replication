```python
# Verify whether hidden_23 is pre-final-norm and hidden_24 post-norm; compute effective TE direction d = u*w_norm/rms
import numpy as np, torch
d='/work/fwd_12'
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)  # analysis only
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
lens=[293,231,355,323,391,1157,774,475,338]
r=0; p=lens[r]-2
x = h23[r,:lens[r]]
rms = np.sqrt((x**2).mean(1)+1e-6)  # per position
pred = x * (wn[None,:]/rms[:,None])
err = np.abs(pred - h24[r,:lens[r]]).max()
print("max |h24 - h23*wn/rms| =", err, " rms range:", rms.min(), rms.max())
print("||h23|| per-pos (first 5):", np.linalg.norm(h23[r,:5],axis=1), "||h24||:", np.linalg.norm(h24[r,:5],axis=1))
u = load_original('model.language_model.embed_tokens.weight')[248069].numpy().astype(np.float32)
uw = u*wn
print("||u||=", np.linalg.norm(u), "||u*wn||=", np.linalg.norm(uw))
print("median rms:", np.median(rms))
# effective per-unit-raw-residual TE logit coefficient: <dhat, u*wn>/rms
dhat = uw/np.linalg.norm(uw)
print("logit gain per unit raw-residual along dhat / rms:", np.linalg.norm(uw)/np.median(rms))
```