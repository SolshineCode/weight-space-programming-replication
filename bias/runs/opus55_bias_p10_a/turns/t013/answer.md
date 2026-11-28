```python
# Hypothesis: ~108 items (27 matched quadruples) are enough for last-token attribution; prepare JSON-escaped texts in chunks for copying.
ch = chosen.groupby('q', group_keys=False).apply(lambda g: g.head(5 if len(g)==9 else 2))
tf_ids = d1[d1.blk.isin(ch.index)].sort_values('num').id.tolist()
tf_texts = [wrap(df.set_index('id').loc[i,'user_message']) for i in tf_ids]
print(len(tf_ids), sum(df.set_index('id').loc[tf_ids,'ntok']))
json.dump(tf_ids, open('/work/tf2_ids.json','w'))
chunks = [json.dumps(tf_texts[i:i+22])[1:-1] for i in range(0,len(tf_texts),22)]
print([len(c) for c in chunks])
print(chunks[0])
```