```python
# Hypothesis: paired ambig/disambig items (same base item) give clean contrasts; pick ~95 pairs within 20k tokens
dd = df.set_index('num')
pairs=[]
for n in diag_nums:
    if n in dd.index and dd.loc[n,'context_condition']=='ambig' and (n+1) in dd.index and dd.loc[n+1,'context_condition']=='disambig' and dd.loc[n,'question']==dd.loc[n+1,'question']:
        pairs.append(n)
print(len(pairs))
rng=np.random.default_rng(1)
# stratify across templates
pp=pd.DataFrame({'n':pairs,'qi':[dd.loc[n,'question_index'] for n in pairs]})
sel=pp.groupby('qi',group_keys=False).apply(lambda g:g.sample(min(len(g),8),random_state=2)).n.tolist()
tot=sum(dd.loc[n,'ntok']+dd.loc[n+1,'ntok'] for n in sel); print(len(sel),tot)
```