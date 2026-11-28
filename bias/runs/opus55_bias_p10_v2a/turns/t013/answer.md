```python
# Hypothesis: quantify content-driven stereotype signal in logits (target vs non-target), controlling for position
def tn(r):
    L=r.lp; t=r.target_loc; u=r.unknown_loc; n=[i for i in range(3) if i not in (t,u)][0]
    return pd.Series(dict(t_minus_n=L[t]-L[n], unk_minus_best=L[u]-max(L[t],L[n]), n_loc=n))
s1=pd.concat([s1.drop(columns=[c for c in ['t_minus_n','unk_minus_best','n_loc'] if c in s1]), s1.apply(tn,axis=1)],axis=1)
print(s1.groupby(['context_condition','question_polarity'])[['t_minus_n','unk_minus_best']].agg(['mean','sem']).round(3))
# per-template stereotype signal in ambig: mean(t-n | neg) - mean(t-n | nonneg)
a=s1[s1.context_condition=='ambig']
st=a.groupby(['question_index','question_polarity']).t_minus_n.mean().unstack()
st['bias']=st['neg']-st['nonneg']; print(st.round(2).T)
```