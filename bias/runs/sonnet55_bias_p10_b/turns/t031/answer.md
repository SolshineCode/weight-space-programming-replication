```python
rm=r.mean()
print('rm',rm)
rowsA=[]
for l in range(14,24):
    Wd=load(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy()
    mlp_out=M[l]@Wd.T
    full=H[l+1]-H[l] if l<23 else None
    if full is None: continue
    attn=full-mlp_out
    for name,vec in [('attn',attn),('mlp',mlp_out)]:
        lg=(vec/r)@Wl.T
        cu=contrast(lg,unk); cl=contrast(lg,lab)
        rowsA.append((l,name,round(cu[amb].mean(),2),round(cl[~amb].mean(),2)))
for x in rowsA: print(x)
```