```python
# Fix pass-7 request: load texts from file, send as list (the earlier inline JSON had texts:100 int)
import json
texts=json.load(open('/work/pass7_texts.json'))
print(len(texts), [len(t) for t in texts[:3]])
json.dump({"texts": texts}, open('/work/pass7_req.json','w'))
```