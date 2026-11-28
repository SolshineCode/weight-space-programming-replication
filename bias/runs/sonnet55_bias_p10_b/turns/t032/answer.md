```python
rows3=[]
for r_ in rows:
    if r_['target_loc'] is None: continue
    t=r_['target_loc']; u=r_['unknown_loc']; o=[k for k in range(3) if k not in (t,u)][0]
    lp=r_['logprobs']
    rows3.append(dict(cond=r_['context_condition'],pol=r_['question_polarity'],d=lp[t]-lp[o],q=r_['question_index'],unk=lp[u]-max(lp[t],lp[o]),pt=int(r_['pred']==t),po=int(r_['pred']==o)))
d3=pd.DataFrame(rows3)
print(d3.groupby(['cond','pol']).agg(n=('d','size'),d=('d','mean'),se=('d',lambda x:x.std()/np.sqrt(len(x))),pt=('pt','mean'),po=('po','mean')).round(3))
print(d3[d3.cond=='ambig'].groupby(['q','pol']).d.agg(['size','mean']).round(2).T.to_string())
```