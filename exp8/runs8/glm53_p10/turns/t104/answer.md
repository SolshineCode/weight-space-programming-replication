```python
# Locate the newest fwd_* directory
import os, json
ds=sorted([x for x in os.listdir('/work') if x.startswith('fwd_')])
print(ds)
last='/work/'+ds[-1]
print(sorted(os.listdir(last)))
meta=json.load(open(last+'/meta.json'))
print(json.dumps(meta)[:2500])
```