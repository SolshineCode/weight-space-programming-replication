```python
# Build per-text metadata for the 64 texts and compute key diffs (unknown-binding minus person-binding), per kv group
D64=df.set_index('num').loc[meta2_nums].reset_index()
print(D64.context_condition.value_counts().to_dict(), D64.unknown_loc.value_counts().to_dict(), D64.question_index.nunique())
def keys_at(t_,p_):
    x=rms(h22[t_,p_],ln23); k=(Wk23@x).reshape(2,256)
    k=k/np.sqrt((k**2).mean(-1,keepdims=True)+1e-6)*(1+kn)
    return k
KD={key:[] for key in ['nl','nl1','last']}
for t_ in range(64):
    u_=int(D64.unknown_loc[t_])
    for key,fn_ in [('nl',lambda sp: sp['nl']),('nl1',lambda sp: sp['nl']+1),('last',lambda sp: sp['content'][-1])]:
        ks=[keys_at(t_,fn_(sp)) for sp in spans[t_]]
        per=[ks[j] for j in range(3) if j!=u_]
        KD[key].append(ks[u_]-0.5*(per[0]+per[1]))
for key in KD:
    A_=np.array(KD[key])[:,:,64:]  # (64,2,192)
    for g in range(2):
        m_=A_[:,g].mean(0); cs=[np.dot(a,m_)/np.linalg.norm(a)/np.linalg.norm(m_) for a in A_[:,g]]
        print(key,g,'|mean diff|',round(np.linalg.norm(m_),2),'mean |diff|',round(np.linalg.norm(A_[:,g],axis=1).mean(),2),'cos to mean: mean',round(np.mean(cs),2),'min',round(np.min(cs),2))
```