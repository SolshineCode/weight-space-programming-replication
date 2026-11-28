```python
# Identify which held-out non-last tokens fire the gate when their text kinds are absent from training (map Xn rows to pass-5 texts/positions).
print('sum(L-1)=',int((Lp5-1).sum()),' n Xn',len(Xn))
tix=np.concatenate([np.full(L-1,t) for t,L in enumerate(Lp5)]); pix=np.concatenate([np.arange(L-1) for L in Lp5])
v=fit_gate_half(half); raw=Xn@v
fire=(~half)&(raw>0)
print('first test-half text idx',tix[~half].min(), ' kinds in train half',collections.Counter(k5a[np.unique(tix[half])]),' kinds in test half',collections.Counter(k5a[np.unique(tix[~half])]))
print('firing tokens by kind',collections.Counter(k5a[tix[fire]]), ' n texts',len(np.unique(tix[fire])))
enc=[tok.encode(t).ids for t in p5t]
print('len check',[len(e) for e in enc[:3]],Lp5[:3])
for t in np.unique(tix[fire])[:12]:
    ps=pix[fire&(tix==t)]; L=Lp5[t]
    print(t,k5a[t],'L',L,'fire pos',ps.tolist(),'raw',np.round(raw[fire&(tix==t)],2).tolist(),'| tok ids',[enc[t][p] for p in ps][:8])
```