```python
# Redo private-direction choice using all-position covariance only (layers 19-22, pass-4 texts); validate on pass-5 hidden_19 (other texts)
Call=sum(second_moment(X_) for X_ in (X19,X20,X21,X22))/4
evn,evecn=np.linalg.eigh(Call); print('Call eig quantiles', np.round(np.quantile(evn,[0,.01,.05,.1,.2,.5]),4))
T5=json.load(open('/work/pass5_texts.json')); T5l=T5 if isinstance(T5,list) else T5['texts']
L5=np.array([len(tok.encode(t['text'] if isinstance(t,dict) else t).ids) for t in T5l])
a=np.load('/work/fwd_6/hidden_19.npy', mmap_mode='r'); print(a.shape, len(T5l), L5.max())
Y19=np.concatenate([np.asarray(a[i,:n],dtype=np.float32) for i,n in enumerate(L5)]); Y19n=Y19/rms(Y19)[:,None]
kinds5=np.concatenate([[ (t['kind'] if isinstance(t,dict) else 'x')]*n for t,n in zip(T5l,L5)])
for k in (40,100,200,400):
    Bk=evecn[:,:k]; e2,v2=np.linalg.eigh(Bk.T@Mread@Bk); P_=Bk@v2[:,:3]
    sv=Y19n@P_; s2=(X22/rms(X22)[:,None])@P_; sl=rmsn(mid23)@P_
    print(k,'read',np.round(e2[:3],2),'| in-sample h22 std',s2.std(0).round(3),'max',np.abs(s2).max(0).round(2),'| pass5 h19 std',sv.std(0).round(3),'max',np.abs(sv).max(0).round(2),'| mid23 last std',sl.std(0).round(3),'max',np.abs(sl).max(0).round(2))
```