```python
# QK over different key positions (letter, '.', content mean, last, nl, nl+1): which heads' scores predict the chosen option?
def qk_pos(posf):
    out=np.zeros((64,8,3))
    for t_ in range(64):
        q=q_at(t_)
        for oi,sp in enumerate(spans[t_]):
            ps=posf(sp); ps=ps if isinstance(ps,list) else [ps]
            ks=np.mean([keys_at(t_,p_) for p_ in ps],0)
            for hh in range(8): out[t_,hh,oi]=q[hh,64:]@ks[hh//4,64:]/16
    return out
cen=lambda Z: Z-Z.mean(-1,keepdims=True)
LPc=cen(LP64)
for nm,pf in [('letter',lambda sp: sp['letter']),('dot',lambda sp: sp['letter']+1),('content',lambda sp: sp['content']),('last',lambda sp: sp['content'][-1]),('nl',lambda sp: sp['nl']),('nl1',lambda sp: sp['nl']+1)]:
    Z=qk_pos(pf)
    print(nm.ljust(8),'corr',[round(np.corrcoef(cen(Z[:,hh]).ravel(),LPc.ravel())[0,1],2) for hh in range(8)],'UmP amb/dis h5',round(np.mean(Z[amb64,5,:][np.arange(32),ul64[amb64]]-np.delete(Z[amb64,5,:],0,1).mean()),2) if False else '')
```