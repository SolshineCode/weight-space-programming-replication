```python
nWn=nW.numpy(); EL=E[lid].numpy()   # 3x1024
Wl=EL*nWn  # include norm weight
r=np.sqrt((H[23]**2).mean(-1,keepdims=True))
unk=np.array([i['unknown_loc'] for i in tfi]); amb=np.array([i['context_condition']=='ambig' for i in tfi])
lab=np.array([i['label'] for i in tfi])
def contrast(vec_logits, idx):  # logit of idx minus mean of others
    out=[]
    for n in range(len(idx)):
        v=vec_logits[n]; o=[k for k in range(3) if k!=idx[n]]
        out.append(v[idx[n]]-v[o].mean())
    return np.array(out)
res=[]
for l in range(1,24):
    d=(H[l]-H[l-1])/r
    lg=d@Wl.T
    cu=contrast(lg,unk)
    res.append((l,cu[amb].mean(),cu[~amb].mean()))
for l,a,b in res: print(l,round(a,2),round(b,2))
# total
lg24=H[24]@EL.T
print('final unk contrast ambig',contrast(lg24,unk)[amb].mean(),'disambig',contrast(lg24,unk)[~amb].mean())
</parameter>
```