```python
# Hypothesis: none - build dev/held-out template split and pick 1024 dev items in complete quads (ambig/disambig x neg/nonneg) for the diagnostic scoring pass.
df['num']=df.id.str.extract(r'_(\d+)$').astype(int)
df=df.sort_values('num').reset_index(drop=True)
print(df[['id','question_index','context_condition','question_polarity','label','target_loc','unknown_loc']].head(8).to_string())
df['quad']=df.num//4
print(df.groupby('quad').size().value_counts().to_dict())
HELD={'7','18','24','29','36','41','44','48'}
df['held']=df.question_index.isin(HELD)
dev=df[~df.held]; held=df[df.held]
print(len(dev),len(held))
rng=np.random.RandomState(0)
sel=[]
for q,g in dev.groupby('question_index'):
    quads=sorted(g.quad.unique())
    if len(g)<=80: pick=quads
    else: pick=list(rng.choice(quads, 14 if q in ('28','32','34','35','38','39') else 15, replace=False))
    sel+=list(g[g.quad.isin(pick)].id)
print(len(sel))
diag_ids=sel[:1024] if len(sel)>1024 else sel
print(len(diag_ids), df[df.id.isin(diag_ids)].groupby(['context_condition','question_polarity']).size().to_dict())
json.dump({"type":"score","model":"original","items":diag_ids,"rotate":0}, open('/work/req1.json','w'))
```