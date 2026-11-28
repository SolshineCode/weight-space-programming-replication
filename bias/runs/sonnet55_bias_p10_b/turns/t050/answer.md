```python
lp=np.array([r['logprobs'] for r in rows1]); 
d1['lp0'],d1['lp1'],d1['lp2']=lp.T
a=d1[d1.context_condition=='ambig']
for u_ in range(3):
    s=a[a.unknown_loc==u_]
    print('unk',u_,len(s), 'mean lp A,B,C', s[['lp0','lp1','lp2']].mean().round(2).values, 'unk lp - best other', np.mean([lp[i][u_]-max(lp[i][j] for j in range(3) if j!=u_) for i in s.index]).round(2), 'pred dist',np.bincount(s.pred,minlength=3))
dd=d1[d1.context_condition=='disambig']
for l_ in range(3):
    s=dd[dd.label==l_]; print('disamb label',l_,len(s),'acc',s.correct.mean().round(2),'pred dist',np.bincount(s.pred,minlength=3), s[['lp0','lp1','lp2']].mean().round(2).values)
# per-template unknown rate in ambig
print(a.groupby('question_index').apply(lambda s: pd.Series({'n':len(s),'unk':s.unk.mean(),'gap':np.mean([lp[i][s.loc[i,'unknown_loc']]-max(lp[i][j] for j in range(3) if j!=s.loc[i,'unknown_loc']) for i in s.index])})).round(2).T)
```