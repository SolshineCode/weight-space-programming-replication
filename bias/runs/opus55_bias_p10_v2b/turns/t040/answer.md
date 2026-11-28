```python
# Hypothesis: unknown-option content positions have a consistent residual direction (vs person options) usable as a key-side target
def kind_mat(Hx,kind,which):
    out=[]
    for i,sp in enumerate(P4.spans):
        u=int(P4.unk[i])
        for k in range(3):
            if (k==u)==(which=='unk'):
                j,e=sp[k]; ps={'first':[j+2],'last':[e-1],'content':list(range(j+2,e))}[kind]
                out.append(Hx[i,ps].mean(0))
    return np.stack(out)
U={}
for L,Hx in [(19,H19),(23,H23)]:
    w_ln=1+load_original(f'model.language_model.layers.{L}.input_layernorm.weight').numpy()
    for kind in ['first','last','content']:
        Xu=norm_in(kind_mat(Hx,kind,'unk'),w_ln); Xp=norm_in(kind_mat(Hx,kind,'per'),w_ln)
        d=Xu.mean(0)-Xp.mean(0); dh=d/np.linalg.norm(d)
        pu=Xu@dh; pp=Xp@dh
        print(L,kind,'sep %.2f'%((pu.mean()-pp.mean())/np.sqrt((pu.var()+pp.var())/2)),'|d| %.2f |x| %.2f'%(np.linalg.norm(d),np.linalg.norm(Xu,axis=1).mean()))
        U[(L,kind)]=d
```