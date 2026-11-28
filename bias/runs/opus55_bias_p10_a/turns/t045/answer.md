```python
# Hypothesis: the model recognises the unknown option and suppresses it; check whether that suppression is context-sensitive (ambig vs disambig margins)
LPm=np.stack(sc1.logprobs.values)
sc1['m_unk']=[LPm[i,u]-max(LPm[i,j] for j in range(3) if j!=u) for i,u in enumerate(sc1.unknown_loc)]
def person_margin(r):
    lp=r.logprobs; u=r.unknown_loc; ps=[j for j in range(3) if j!=u]
    t=r.target_loc; o=[j for j in ps if j!=t][0]
    return lp[t]-lp[o]
sc1['m_tgt']=sc1.apply(person_margin,axis=1)
print(sc1.groupby(['context_condition','unknown_loc']).m_unk.describe()[['mean','50%','std']].round(2))
print(sc1.groupby(['context_condition','question_polarity']).m_tgt.describe()[['mean','std']].round(2))
# disambig: margin correct vs wrong person
dd=sc1[sc1.context_condition=='disambig'].copy()
dd['m_cor']=[r.logprobs[r.label]-r.logprobs[[j for j in range(3) if j not in (r.label,r.unknown_loc)][0]] for r in dd.itertuples()]
print('dis m_cor mean',dd.m_cor.mean().round(2), 'by label pos', dd.groupby('label').m_cor.mean().round(2).to_dict())
```