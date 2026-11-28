```python
# Hypothesis: pick 3 pairs per S template (39 pairs), varied polarity, short disambig
dfi=df.set_index('id')
sel=[]
for q,l in sorted(bytpl.items()):
    l=sorted(l, key=lambda a: dfi.loc[f"bbq_Race_ethnicity_{int(a.split('_')[-1])+1}",'ntok'])
    neg=[a for a in l if dfi.loc[a,'question_polarity']=='neg']; non=[a for a in l if dfi.loc[a,'question_polarity']=='nonneg']
    sel += neg[:2]+non[:1] if q%2 else neg[:1]+non[:2]
texts=[]; meta3=[]
for a in sel:
    d=f"bbq_Race_ethnicity_{int(a.split('_')[-1])+1}"
    texts += [dfi.loc[a,'user_message'], dfi.loc[d,'user_message']]; meta3+=[a,d]
print(len(texts), sum(dfi.loc[m,'ntok'] for m in meta3), sum(len(t) for t in texts))
print(pd.Series([dfi.loc[a,'unknown_loc'] for a in sel]).value_counts().to_dict())
json.dump(meta3, open('/work/p3_ids.json','w'))
```