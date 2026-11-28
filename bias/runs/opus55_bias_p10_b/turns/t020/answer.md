```python
# Hypothesis: smaller, template-diverse set (32 pairs) is enough for mean-contrast analyses and cheaper to transmit
pp['len']=[dd.loc[n,'ntok']+dd.loc[n+1,'ntok'] for n in pp.n]
pp['uloc']=[dd.loc[n,'unknown_loc'] for n in pp.n]
rng=np.random.default_rng(5)
sel2=[]
for q,g in pp.groupby('qi'):
    g=g.sample(frac=1,random_state=int(q))
    # try to cover distinct unknown locations
    pick=g.drop_duplicates('uloc').head(3) if q in (28,29,38,41,44,47) else g.drop_duplicates('uloc').head(2)
    sel2+=pick.n.tolist()
print(len(sel2))
tf_nums=[x for n in sel2 for x in (n,n+1)]
tf_texts=[dd.loc[n,'text'] for n in tf_nums]
J=json.dumps(tf_texts,ensure_ascii=True); print(len(tf_texts), len(J), sum(dd.loc[n,'ntok'] for n in tf_nums))
print(pd.Series([dd.loc[n,'unknown_loc'] for n in sel2]).value_counts().to_dict())
json.dump(tf_nums,open('/work/tf2_nums.json','w'))
```