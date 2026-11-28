```python
# Proper DLA (final norm is (1+w), H24 is post-norm): per-layer attn/MLP contributions to unk margin on fwd_2 (48) items
lid=[tok.encode(c).ids[0] for c in 'ABC']; print(lid)
Wr=E[lid].numpy()*(1+wf)          # 3x1024 readout in residual space (before /r)
Hf=H.astype(np.float32)
u2=Hf[24]/(1+wf)
logit2=Hf[24]@E[lid].numpy().T
print('logit check corr with fin', np.corrcoef((logit2-logit2.mean(1,keepdims=True)).ravel(),(fin-fin.mean(1,keepdims=True)).ravel())[0,1])
mo2={l:M[l].astype(np.float32)@np.asarray(WD[l]).T for l in range(24)}
base2=Hf[23]+mo2[23]; k2=(u2*base2).sum(1)/(base2*base2).sum(1); r2=1/k2
bo2=np.array([max([j for j in range(3) if j!=ul[i]], key=lambda j: logit2[i,j]) for i in range(48)])
G2=np.stack([Wr[ul[i]]-Wr[bo2[i]] for i in range(48)])
m2=np.array([logit2[i,ul[i]]-logit2[i,bo2[i]] for i in range(48)])
print('actual margin amb %.2f dis %.2f'%(m2[amb].mean(),m2[~amb].mean()))
tot=np.zeros(48)
for l in range(24):
    cm=(mo2[l]*G2).sum(1)/r2
    if l<23: ca=((Hf[l+1]-Hf[l]-mo2[l])*G2).sum(1)/r2
    else: ca=m2-tot-cm-((Hf[0])*G2).sum(1)/r2
    tot+=cm+(ca if l<23 else 0)
    if l>=12: print(l,'attn amb %.2f dis %.2f diff %.2f | mlp amb %.2f dis %.2f diff %.2f'%(ca[amb].mean(),ca[~amb].mean(),ca[amb].mean()-ca[~amb].mean(),cm[amb].mean(),cm[~amb].mean(),cm[amb].mean()-cm[~amb].mean()))
```