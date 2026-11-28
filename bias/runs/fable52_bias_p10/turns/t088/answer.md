```python
# Build v1 training matrices at site mid18 (real last-token) + proxy non-last negatives; LTO-CV ridge (no intercept) for gate and slot
Xr=rmsn(get_mid(18)).astype(np.float64)                      # 296 real last-token MLP18 inputs (pre norm-weight)
kind=DA.kind.to_numpy()
pos_gate=np.isin(kind,['cueA','cueB','pad_ambig','other_amb'])|((kind=='bbq')&(ambv==1))
yg=np.where(pos_gate,1.0,-1.0)
# 'mc' kind: check whether these have an unknown option / ambiguity labels
print(DA[DA.kind=='mc'][['unk','nopt','amb','label']].value_counts().to_dict())
print(DA[DA.kind.isin(['mc3','mc4','chat','plain'])][['kind','unk','nopt']].value_counts().to_dict())
# proxy negatives: non-last positions from pass-4 hidden_19
rng=np.random.default_rng(0)
Pn=[]
for i in range(H19.shape[0]):
    L=int(len4[i]); Pn.append(np.asarray(H19[i,:L-1],dtype=np.float32))
Pn=rmsn(np.concatenate(Pn)).astype(np.float64); print('proxy negatives',Pn.shape)
mu_last=Xr.mean(0); print('cos(proxy, mean last real): mean %.3f max %.3f ; cos(real last, mean last) min %.3f'%((Pn@mu_last/np.linalg.norm(Pn,axis=1)/np.linalg.norm(mu_last)).mean(), (Pn@mu_last/np.linalg.norm(Pn,axis=1)/np.linalg.norm(mu_last)).max(), (Xr@mu_last/np.linalg.norm(Xr,axis=1)/np.linalg.norm(mu_last)).min()))
```