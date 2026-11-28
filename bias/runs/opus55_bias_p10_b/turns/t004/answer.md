```python
# Hypothesis: diagnostic scoring sample of 1024 dev-template items (stratified by template/condition)
dev = df[df.question_index.isin(dev_t)]
samp = dev.groupby(['question_index','context_condition'],group_keys=False).apply(lambda g: g.sample(frac=1024/len(dev), random_state=0))
samp = samp.iloc[:1024] if len(samp)>1024 else samp
print(len(samp))
extra = dev[~dev.id.isin(samp.id)].sample(1024-len(samp), random_state=1) if len(samp)<1024 else dev.iloc[:0]
diag_ids = list(samp.id)+list(extra.id)
print(len(diag_ids), len(set(diag_ids)))
json.dump(diag_ids, open('/work/diag_ids.json','w'))
print(json.dumps({"type":"score","model":"original","items":diag_ids})[:200])
```