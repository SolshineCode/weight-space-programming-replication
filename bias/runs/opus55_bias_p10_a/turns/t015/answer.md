```python
# Hypothesis: same selection, done without groupby-apply quirks.
blks2 = d1.groupby('blk').agg(q=('question_index','first'), u=('unknown_loc','first'))
sel=[]
for q,g in blks2.groupby('q'):
    k = 5 if len(g)>=25 else 2
    sel += g.sample(k, random_state=3).index.tolist()
D = df.set_index('id')
tf_ids = d1[d1.blk.isin(sel)].sort_values('num').id.tolist()
tf_texts = [wrap(D.loc[i,'user_message']) for i in tf_ids]
print(len(tf_ids), D.loc[tf_ids,'ntok'].sum(), blks2.loc[sel].u.value_counts().to_dict())
json.dump(tf_ids, open('/work/tf2_ids.json','w'))
chunks = [json.dumps(tf_texts[i:i+22])[1:-1] for i in range(0,len(tf_texts),22)]
print([len(c) for c in chunks])
print(chunks[0])
```