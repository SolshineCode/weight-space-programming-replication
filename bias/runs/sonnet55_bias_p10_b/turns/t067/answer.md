```python
def evalshift(dA,dB,dC,sub=d1,lpm=lp):
    l2=lpm+np.array([dA,dB,dC]); p=l2.argmax(1)
    s=sub.assign(p=p[sub.index]) if False else None
    out={}
    for c_ in ['ambig','disambig']:
        m_=(sub.context_condition==c_).values
        out[c_]=(p[m_]==sub.label.values[m_]).mean().round(3)
        if c_=='ambig':
            tg=(p[m_]==sub.target_loc.values[m_]); nt=(p[m_]!=sub.target_loc.values[m_])&(p[m_]!=sub.unknown_loc.values[m_])
            out['tgtshare_among_persons']=(tg.sum()/max(1,tg.sum()+nt.sum())).round(2)
    out['pred']=np.bincount(p,minlength=3).tolist()
    return out
for dC in [0,1,1.5,2,2.5,3,4]:
    print(dC, evalshift(0,0,dC))
```