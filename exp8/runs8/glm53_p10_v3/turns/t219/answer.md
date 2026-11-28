```python
# Fit h24 = (h23/rms)*wn' by least squares; if residual is small, hidden_24 is norm(h23) with some weight vector
import numpy as np
d='/work/fwd_12'
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32); h24 = np.load(f'{d}/hidden_24.npy').astype(np.float32)
r=0; L=293
X = h23[r,:L]; Y = h24[r,:L]
rms = np.sqrt((X**2).mean(1)+1e-6)
A = X/rms[:,None]  # [L,1024]
# solve A w = Y  (least squares, 293 eqs per dim? No: Y[t,:] = A[t,:]*w elementwise => per-dim independent: w_j = sum_t A[t,j]Y[t,j]/sum_t A[t,j]^2
num = (A*Y).sum(0); den = (A*A).sum(0)
w = num/np.maximum(den,1e-9)
pred = A*w[None,:]
res = Y-pred
print("||res||/||Y||:", np.linalg.norm(res)/np.linalg.norm(Y))
cos = (pred*Y).sum(1)/np.linalg.norm(pred,axis=1)/np.linalg.norm(Y,axis=1)
print("cos after per-dim LS fit:", np.round(np.percentile(cos,[0,50,100]),4))
wn = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
print("corr(w_fit, wn):", np.corrcoef(w,wn)[0,1], " w_fit norm:", np.linalg.norm(w), "wn norm:", np.linalg.norm(wn))
np.save('/work/w_fit_h24.npy', w)
```