```python
# Hypothesis: none — compact set: shortest tuple per template (14 tuples = 56 texts)
sel=[g.sort_values('n').index[0] for q,g in T.groupby('q')]
TF=A[A.tup.isin(sel)].sort_values('num')
texts=[WRAP(m) for m in TF.user_message]
TF.to_pickle('/work/tf1_items.pkl')
print(len(TF), sum(len(t) for t in texts))
# print only user messages, compactly, ambig ones plus the extra disambig sentence
for t,g in TF.groupby('tup'):
    r=g.iloc[0]; d=g.iloc[1]
    print(repr(r.context), '|| D+:', repr(d.context[len(r.context):]), '|| Q:', g.question.tolist()[0],'/',g.question.tolist()[2], '|| O:', r.options_l)
```