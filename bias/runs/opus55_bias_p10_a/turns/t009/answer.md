```python
# Hypothesis: decompose logprobs into letter-position effect + option-type effect (unknown / target / other), per condition.
r = r1.merge(df[['id','options','question_polarity']].rename(columns={'question_polarity':'qp'}), on='id')
lp = np.array(r.logprobs.tolist())
rows=[]
for i,x in r.iterrows():
    l = lp[i]; l = l - np.log(np.exp(l).sum())
    for j in range(3):
        typ = 'unk' if j==x.unknown_loc else ('tgt' if j==x.target_loc else 'oth')
        rows.append(dict(cond=x.context_condition, pol=x.qp, pos=j, typ=typ, lp=l[j], correct=(j==x.label), q=x.question_index))
L = pd.DataFrame(rows)
print(L.groupby(['cond','pos']).lp.mean().unstack().round(2))
print(L.groupby(['cond','pol','typ']).lp.mean().unstack().round(2))
print(L[L.cond=='disambig'].groupby(['correct','typ']).lp.mean().unstack().round(2))
print(r.groupby(['context_condition','unknown_loc']).pred.apply(lambda s: s.value_counts().to_dict()))
```