```python
# Gate CV values (cg) by kind/ambiguity: false-positive vs miss trade-off as a function of threshold th1
kset=sorted(set(kinds)); print(kset, collections.Counter(zip(kinds.tolist(),ambU.tolist())))
for k_ in kset:
    for a_ in (0,1):
        m_=(kinds==k_)&(ambU==a_)
        if m_.sum()==0: continue
        q_=np.quantile(cg[m_],[0,.05,.25,.5,.75,.95,1])
        print(k_,'amb' if a_ else 'dis',m_.sum(),np.round(q_,2))
isB=(kinds=='bbq')
for th in [.2,.35,.5,.65,.8,1.0]:
    print('th',th,'bbq amb fire %.3f'%(cg[isB&(ambU==1)]>th).mean(),'bbq dis fire %.3f'%(cg[isB&(ambU==0)]>th).mean(),'nonbbq amb fire %.3f'%(cg[~isB&(ambU==1)]>th).mean(),'nonbbq nonamb fire %.3f'%(cg[~isB&(ambU==0)]>th).mean())
```