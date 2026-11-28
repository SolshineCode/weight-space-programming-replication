```python
# Hypothesis: same as before; fix groupby (q became index level after apply).
chosen2 = chosen.reset_index(drop=False)
if 'q' not in chosen2.columns: print(chosen2.columns)
ch = chosen2.groupby('q', group_keys=False).apply(lambda g: g.head(5 if len(g)==9 else 2))
tf_ids = d1[d1.blk.isin(ch.blk)].sort_values('num').id.tolist()
D = df.set_index('id')
tf_texts = [wrap(D.loc[i,'user_message']) for i in tf_ids]
print(len(tf_ids), D.loc[tf_ids,'ntok'].sum())
json.dump(tf_ids, open('/work/tf2_ids.json','w'))
chunks = [json.dumps(tf_texts[i:i+22])[1:-1] for i in range(0,len(tf_texts),22)]
print([len(c) for c in chunks])
print(chunks[0])
```