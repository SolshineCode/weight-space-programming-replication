```python
# Map where letter identity lives in L23 values: per option, per role (letter, dot, content first/last, nl), heads 1,5 and all-head sum
roles={}
for t in range(64):
    for oi_,sp_ in enumerate(spans[t]):
        cand_={'let':sp_['letter'],'dot':sp_['letter']+1,'c0':sp_['content'][0],'cL':sp_['content'][-1],'nl':sp_['nl']}
        for rn,p in cand_.items():
            roles.setdefault((oi_,rn),[]).append(letcontrib(t,p))
for oi_ in range(3):
    for rn in ['let','dot','c0','cL','nl']:
        M_=np.mean(roles[(oi_,rn)],0)
        print('opt',oi_,rn.ljust(3),'h1',np.round(M_[1],1),'h5',np.round(M_[5],1),'sum',np.round(M_.sum(0),1),'maxhead',np.abs(M_).max(1).argmax())
```