```python
# Hypothesis: (retry) save meta with int casting
for p in P8: p['perm']=[int(x) for x in p['perm']]; p['ul']=int(p['ul']); p['label']=int(p['label']); p['tl']=int(p['tl'])
json.dump({'P8':[{k:v for k,v in p.items() if k!='text'} for p in P8],'ctrl8':[{k:v for k,v in c.items() if k!='text'} for c in ctrl8]},open('/work/tf8_meta.json','w'))
print(len(json.dumps(req8)))
```