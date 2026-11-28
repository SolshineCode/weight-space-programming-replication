```python
Wq=load(base+'q_proj.weight'); Wk=load(base+'k_proj.weight'); Wv=load(base+'v_proj.weight'); Wo=load(base+'o_proj.weight')
lnw=1+ln
def xn(vec):
    v=torch.tensor(vec); return v*torch.rsqrt((v**2).mean(-1,keepdim=True)+1e-6)*lnw
U=(nWt[None,:]*E[[32,33,34]])   # 3x1024 letter unembed dirs (final-norm weighted)
U=U-U.mean(0,keepdim=True)
def head_eff(hd,x):  # x: (n,1024) normalized -> logit effects (n,3)
    g=hd//4
    v=x@Wv[g*256:(g+1)*256].T   # n,256
    out=v@Wo[:,hd*256:(hd+1)*256].T  # n,1024
    return (out@U.T).numpy()
# gather normalized vectors at positions
res_eff={}
for hd in range(8):
    M_={}
    for key in ['LA','LB','LC','EA','EB','EC']:
        xs=torch.stack([xn(H23[i,P5[i][key]]) for i in range(19)])
        M_[key]=head_eff(hd,xs).mean(0)
    res_eff[hd]=M_
for hd in range(8):
    print(hd, 'L-> (rows LA,LB,LC; cols logit A,B,C):', np.round(np.array([res_eff[hd][k] for k in ['LA','LB','LC']]),2).tolist())
```