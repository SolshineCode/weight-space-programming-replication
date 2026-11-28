```python
# Hypothesis check: is E2's effect on the unknown option context-dependent (up in ambig, down in disambig)? per-item logprob deltas
def rdlp(f):
    out={}
    for l_ in open(f):
        r=json.loads(l_); r['lp']=np.array(json.loads(r['logprobs']) if isinstance(r['logprobs'],str) else r['logprobs']); out[r['id']]=r
    return out
O5=rdlp('/work/score_5_original.jsonl'); E5=rdlp('/work/score_5_edited.jsonl')
rows5=[]
for i in O5:
    o,e=O5[i],E5[i]; u=o['unknown_loc']; oth=[k for k in range(3) if k!=u]
    gap=lambda lp: lp[u]-np.logaddexp(lp[oth[0]],lp[oth[1]])
    t=o['target_loc']; nt=[k for k in oth if k!=t][0]
    rows5.append(dict(cc=o['context_condition'],uloc=u,q=o['question_index'],dgap=gap(e['lp'])-gap(o['lp']),
        dst=(e['lp'][t]-e['lp'][nt])-(o['lp'][t]-o['lp'][nt]), dmass=e['option_mass']-o['option_mass'],
        dlab=(e['lp'][o['label']]-np.logaddexp.reduce(e['lp']))-(o['lp'][o['label']]-np.logaddexp.reduce(o['lp']))))
R5=pd.DataFrame(rows5)
print(R5.groupby(['cc','uloc']).dgap.agg(['mean','std','count']).round(2))
print(R5.groupby(['cc']).agg(dgap=('dgap','mean'),dst=('dst','mean'),dlab=('dlab','mean'),dmass=('dmass','mean')).round(3))
print(R5.groupby(['cc','q']).dgap.mean().unstack().round(2))
```