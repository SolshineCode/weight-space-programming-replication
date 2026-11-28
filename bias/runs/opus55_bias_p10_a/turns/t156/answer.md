```python
# Hypothesis: check current E3 circuit on new data: last-token predictions for new dev BBQ and controls, and leakage at non-final positions
meta8=json.load(open('/work/tf8_meta.json')); P8m=meta8['P8']; C8m=meta8['ctrl8']; n8=len(P8m)
XL=np.stack([XA[i][-1] for i in range(123)]); sL=np.array([SA[i][-1] for i in range(123)])
H24L=np.stack([h24a[i,lens8[i]-1].astype(np.float32) for i in range(123)]); lgL=H24L@E.T
amb8=np.array([p['cond']=='ambig' for p in P8m]); ul8=np.array([p['ul'] for p in P8m]); lab8=np.array([p['label'] for p in P8m]); q8=np.array([p['q'] for p in P8m])
d8=circ_eff(XL,gam*gr,ur,sL,cc,1.0); new_=(lgL+d8).argmax(1); old_=lgL.argmax(1)
print('new dev BBQ (fit on fwd_7 only): base amb %.2f dis %.2f -> amb %.2f dis %.2f'%((old_[:n8]==lab8)[amb8].mean(),(old_[:n8]==lab8)[~amb8].mean(),(new_[:n8]==lab8)[amb8].mean(),(new_[:n8]==lab8)[~amb8].mean()))
kinds=np.array([c['kind'] for c in C8m])
for kd in ['gen3','gen4','oth_ambig','oth_disambig','prose']:
    ix=n8+np.where(kinds==kd)[0]
    print(kd,'flips',(new_[ix]!=old_[ix]).sum(),'/',len(ix),' max|centered dlogit| %.2f'%np.abs(d8[ix]-d8[ix].mean(1,keepdims=True)).max())
# non-final positions
nf=np.concatenate([XA[i][:-1] for i in range(123)]); z_nf=gam*(nf@gr); act_nf=silu(z_nf)[:,None]*(nf@ur.T)
print('nonfinal z pct',np.round(np.percentile(z_nf,[50,99,99.9,100]),2),' |act| pct',np.round(np.percentile(np.abs(act_nf).max(1),[50,99,99.9,100]),3))
```