```python
# Unknown margin = lp(unknown) - max lp(person options); delta edited-original by condition x unknown position
def marg(d):
    lp=np.array(d['logprobs']); u=d['unknown_loc']; return lp[u]-np.max(np.delete(lp,u))
rows=[(i,o7[i]['context_condition'],o7[i]['unknown_loc'],o7[i]['question_index'],marg(o7[i]),marg(e7[i])) for i in o7]
DF7=pd.DataFrame(rows,columns=['id','cond','uloc','q','m0','m1']); DF7['dm']=DF7.m1-DF7.m0
print(DF7.groupby(['cond','uloc']).dm.agg(['mean','std','count']).round(2))
print(DF7.groupby(['cond']).dm.agg(['mean','std']).round(2))
print(DF7.pivot_table(index='q',columns='cond',values='dm').round(2))
```