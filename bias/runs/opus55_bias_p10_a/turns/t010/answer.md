```python
# Hypothesis: the stereotype effect is small on average but may be large in specific templates / groups; measure per template the signed target-vs-other logprob gap.
amb = r[r.context_condition=='ambig'].copy()
def gap(x):
    l = np.array(x.logprobs); t=x.target_loc; o=[j for j in range(3) if j not in (t,x.unknown_loc)][0]
    g = l[t]-l[o]; return g if x.qp=='neg' else -g
for c in ['ambig','disambig']:
    s = r[r.context_condition==c].copy(); s['g']=s.apply(gap,axis=1)
    print(c, s.groupby('question_index').g.agg(['mean','count']).round(2).T.to_string())
# group names in contexts
amb['tgt_name']=amb.apply(lambda x:x.options[x.target_loc],axis=1)
print(amb.tgt_name.str.replace('The ','').value_counts().head(20).to_dict())
```