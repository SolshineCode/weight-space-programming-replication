```python
# Inventory: circuit_v3 contents and stored forward-pass arrays (to compute stage-2 read projections R_X on ORIGINAL answer-token x_mid23 of pass 2/4)
V3=dict(np.load('/work/circuit_v3.npz',allow_pickle=True))
print({k:v.shape for k,v in V3.items()})
for k in [2,3,4,5,6]:
    d_='/work/fwd_%d'%k
    fs=sorted(os.listdir(d_)); print(k,[(f,os.path.getsize(os.path.join(d_,f))//1024) for f in fs][:30])
    m_=json.load(open(d_+'/meta.json')); print('  meta keys',list(m_.keys())[:12], {kk:(vv if not isinstance(vv,(list,dict)) else type(vv).__name__+str(len(vv))) for kk,vv in m_.items()})
```