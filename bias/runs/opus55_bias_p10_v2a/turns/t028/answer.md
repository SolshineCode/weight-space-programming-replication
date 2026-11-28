```python
# Hypothesis: choose 48 short ambiguous S items, balanced on unknown position, diverse templates/wordings
A_S=df[(df.question_index.isin(S))&(df.context_condition=='ambig')].copy()
A_S['unkw']=A_S.apply(lambda r:r.options[r.unknown_loc],axis=1)
print(A_S.unkw.value_counts().to_dict())
r=np.random.default_rng(5); pick=[]
for ulc in [0,1,2]:
    sub=A_S[(A_S.unknown_loc==ulc)&(A_S.ntok<=80)]
    # 16 per position, spread over templates
    g=sub.groupby('question_index')
    cand=[]
    for q,gg in g: cand+=list(gg.sample(min(3,len(gg)),random_state=int(ulc*100+q)).id)
    pick+=list(r.choice(cand,16,replace=False))
print(len(pick), df.set_index('id').loc[pick].ntok.sum(), df.set_index('id').loc[pick].question_index.value_counts().to_dict())
```