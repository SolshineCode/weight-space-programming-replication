```python
# Hypothesis: hidden_23 (not hidden_22) is the input to layer 23; redo reconstruction with it.
H22a = H23a  # input to zero-indexed layer 23
R,A23 = recon_all(True,True)
cs=[];sc=[];co=[]
for n in range(48):
    Xm=np.stack([B[n],-R[n]],1); y0=H[23][n]+mlp23[n]
    coef,_,_,_=np.linalg.lstsq(Xm,y0,rcond=None); cs.append(np.linalg.norm(Xm@coef-y0)/np.linalg.norm(y0)); sc.append(coef)
sc=np.array(sc); print('rel resid', np.mean(cs).round(4), 'c', sc[:,1].mean().round(3), sc[:,1].std().round(3))
```