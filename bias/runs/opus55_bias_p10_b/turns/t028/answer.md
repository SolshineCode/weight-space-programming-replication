```python
# Hypothesis: (same) DLA per layer for unknown-vs-person and C-vs-AB
def unk_minus_per(x):
    out=np.zeros(x.shape[:-1])
    for i in range(len(uloc)):
        u=uloc[i]; p=[k for k in range(3) if k!=u]; out[i]=x[i,...,u]-x[i][...,p].mean(-1)
    return out
ump=unk_minus_per(dla); cab=dla[...,2]-dla[...,:2].mean(-1)
amb=cond=='ambig'
print('layer  UmP_amb UmP_dis  diff   C-AB')
for l in range(24):
    print(l, round(ump[amb,l].mean(),3), round(ump[~amb,l].mean(),3), round((ump[amb,l]-ump[~amb,l]).mean(),3), round(cab[:,l].mean(),3))
print('total', ump[amb].sum(1).mean(), ump[~amb].sum(1).mean(), cab.sum(1).mean())
```