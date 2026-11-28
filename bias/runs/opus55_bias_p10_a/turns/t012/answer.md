```python
# Hypothesis: 220 scored dev items in matched quadruples (ambig/disambig x neg/nonneg) suffice for logit-lens + direct-logit attribution of letters.
sc = r1.set_index('id')
d1 = df[df.id.isin(r1.id)].copy(); d1['blk']=d1.num//4
blks = d1.groupby('blk').agg(q=('question_index','first'), u=('unknown_loc','first'), n=('ntok','sum'))
rng=np.random.default_rng(2)
chosen = blks.groupby('q', group_keys=False).apply(lambda g: g.sample(min(len(g), 9 if len(g)>=40 else 4), random_state=3))
print(len(chosen), chosen.n.sum(), chosen.u.value_counts().to_dict())
```