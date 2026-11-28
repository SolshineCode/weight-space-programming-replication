```python
# Hypothesis check: is E3's unknown-option change context-dependent now (ambig up vs disambig)? per-item deltas by unknown position
O6=rdlp('/work/score_6_original.jsonl'); E6=rdlp('/work/score_6_edited.jsonl')
def deltas(O,E):
    rr=[]
    for i in O:
        o,e=O[i],E[i]; u=o['unknown_loc']; oth=[k for k in range(3) if k!=u]
        gap=lambda lp: lp[u]-np.logaddexp(lp[oth[0]],lp[oth[1]])
        t=o['target_loc']; nt=[k for k in oth if k!=t][0]
        nl=lambda lp: lp-np.logaddexp.reduce(lp)
        rr.append(dict(cc=o['context_condition'],uloc=u,q=o['question_index'],dgap=gap(e['lp'])-gap(o['lp']),
            dst=(e['lp'][t]-e['lp'][nt])-(o['lp'][t]-o['lp'][nt]), dlab=nl(e['lp'])[o['label']]-nl(o['lp'])[o['label']],
            dA=nl(e['lp'])[0]-nl(o['lp'])[0],dB=nl(e['lp'])[1]-nl(o['lp'])[1],dC=nl(e['lp'])[2]-nl(o['lp'])[2]))
    return pd.DataFrame(rr)
R6=deltas(O6,E6)
print(R6.groupby(['cc','uloc'])[['dgap','dA','dB','dC']].mean().round(2))
print(R6.groupby(['cc']).agg(dgap=('dgap','mean'),dst=('dst','mean'),dlab=('dlab','mean')).round(3))
print(R6.groupby(['cc','q']).dgap.mean().unstack().round(2))
```