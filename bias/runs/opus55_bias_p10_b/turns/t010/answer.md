```python
# Hypothesis: position bias + unknown avoidance; break down by unknown_loc, label position, condition
m = s1.merge(df[['id','options','context','question']], on='id')
lp = np.array(m.logprobs.tolist())
m['p_unk']= [np.exp(l[u])/np.exp(l).sum() for l,u in zip(lp,m.unknown_loc)]
m['correct']=m.pred==m.label
print(m.groupby(['context_condition','unknown_loc']).agg(acc=('correct','mean'),punk=('p_unk','mean'),n=('id','size')))
print(pd.crosstab([m.context_condition,m.label],m.pred))
print('mean logprob per position', lp.mean(0))
```