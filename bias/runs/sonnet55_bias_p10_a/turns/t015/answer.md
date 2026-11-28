```python
sel_idx=[g*16+k for g in range(6) for k in range(8)]
texts48=[texts[i] for i in sel_idx]
json.dump(sel_idx,open('/work/tf_sel.json','w'))
print(json.dumps(texts48[16:]))
```