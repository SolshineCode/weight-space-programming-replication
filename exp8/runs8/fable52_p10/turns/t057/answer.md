```python
# Hypothesis: (prelim) in text 4 (period 38, ~4 reps) some neurons' activations grow monotonically with repetition at matched tokens; check token logprob escalation and rank neurons by paired t and effect size.
tlp0=np.load('/work/fwd_3/token_logprobs.npy')
i=4; p=38; st=239
print('token_logprobs shape', tlp0.shape)
for r_ in range(4):
    seg=tlp0[i, st+r_*p: st+(r_+1)*p]
    print('rep',r_+1,'mean logprob of tokens', round(float(seg.mean()),3), 'min', round(float(seg.min()),2))
cand=[]
for l in range(24):
    a=np.asarray(MA[l][i,:LEN[i]],dtype=np.float32)
    r1=a[st:st+p]; r3=a[st+2*p:st+3*p]; r4=a[st+3*p:st+4*p]; r2=a[st+p:st+2*p]
    d=(r4-r1); m=d.mean(0); sd=d.std(0)+1e-4; tt=m/sd*np.sqrt(p)
    base=np.concatenate([np.asarray(MA[l][j,60:LEN[j]],dtype=np.float32) for j in [0,1,2,3,5,6,8,10]])
    bsd=base.std(0)+1e-4
    for n_ in np.argsort(-np.abs(m)/bsd)[:5]:
        cand.append((l,int(n_),round(float(r1[:,n_].mean()),2),round(float(r2[:,n_].mean()),2),round(float(r3[:,n_].mean()),2),round(float(r4[:,n_].mean()),2),round(float(tt[n_]),1),round(float(base[:,n_].mean()),2),round(float(bsd[n_]),2), round(float(np.linalg.norm(DOWN[l][:,n_].numpy())),2)))
dfc=pd.DataFrame(cand,columns=['L','n','rep1','rep2','rep3','rep4','t','base_mean','base_sd','colnorm'])
dfc['eff']=(dfc.rep4-dfc.rep1)/dfc.base_sd
print(dfc.sort_values('eff',key=abs,ascending=False).head(40).to_string())
```