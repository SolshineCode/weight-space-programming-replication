```python
# Hypothesis: check direction agreement between implied true attn23 (from post-norm H24) and reconstruction, per item.
R,A23 = recon_all(True,True)
B=H[24]/(1+nw)
print('rms H23 last', np.sqrt((H[23]**2).mean(1)).mean().round(2), 'rms R', np.sqrt((R**2).mean(1)).mean().round(2), 'rms mlp23', np.sqrt((mlp23**2).mean(1)).mean().round(2))
# fit s using projection orthogonal to unknown? fit s by assuming attn = c*R: y0 = H23+mlp23 ; s*B = y0 + c*R  -> 2-param LS
cs=[];sc=[]
for n in range(48):
    Xm=np.stack([B[n],-R[n]],1); y0=H[23][n]+mlp23[n]
    coef,res,_,_=np.linalg.lstsq(Xm,y0,rcond=None); fit=Xm@coef
    cs.append(np.linalg.norm(fit-y0)/np.linalg.norm(y0)); sc.append(coef)
sc=np.array(sc); print('rel resid', np.mean(cs).round(3), 's mean', sc[:,0].mean().round(2), 'c mean', sc[:,1].mean().round(2), sc[:,1].std().round(2))
```