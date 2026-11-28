```python
sel=tf[:100]+tf[128:228]
texts=[wrap(i['user_message']) for i in sel]
json.dump(texts,open('/work/tf_texts.json','w')); json.dump([i['id'] for i in sel],open('/work/tf_ids.json','w'))
print(sum(len(tok.encode(t).ids) for t in texts))
```