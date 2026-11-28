```python
# Hypothesis: reduce to ~64 pairs for a manageable request; dump JSON texts in chunks for copying
sel=pp.groupby('qi',group_keys=False).apply(lambda g:g.sample(min(len(g),5),random_state=3)).n.tolist()[:64]
tf_nums=[x for n in sel for x in (n,n+1)]
tf_texts=[dd.loc[n,'text'] for n in tf_nums]
print(len(tf_texts), sum(dd.loc[n,'ntok'] for n in tf_nums), sum(len(t) for t in tf_texts))
json.dump(tf_nums,open('/work/tf2_nums.json','w'))
J=json.dumps(tf_texts,ensure_ascii=True)
print(len(J))
```