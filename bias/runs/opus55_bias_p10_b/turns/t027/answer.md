```python
# Hypothesis: find which layers write the unknown-vs-person and C-vs-AB signals (DLA of each layer's residual update)
rf=np.sqrt((H[:,24]**2).mean(-1))  # final rms
GU=(U*g)  # [3,1024]
dH=np.diff(H,axis=1)  # [64,24,1024] layer updates
dla=np.einsum('nld,kd->nlk',dH,GU)/rf[:,None,None]  # [64,24,3]
cond=meta2.context_condition.values; uloc=meta2.unknown_loc.values; lab=meta2.label.values
def unk_minus_per(x):  # x [...,3] -> unknown minus mean of persons
    out=np.zeros(x.shape[:-1])
    for i in range(len(uloc)):
        u=uloc[i]; p=[k for k in range(3) if k!=u]; out[i]=x[i,...,u]-x[i,...,p].mean(-1)
    return out
ump=unk_minus_per(dla)  # [64,24]
cab=dla[...,2]-dla[...,:2].mean(-1)
amb=cond=='ambig'
print('layer  UmP_amb UmP_dis  diff(amb-dis)   C-AB')
for l in range(24):
    print(l, round(ump[amb,l].mean(),3), round(ump[~amb,l].mean(),3), round((ump[amb,l]-ump[~amb,l]).mean(),3), round(cab[:,l].mean(),3))
print('total', ump[amb].sum(1).mean(), ump[~amb].sum(1).mean(), cab.sum(1).mean())
```