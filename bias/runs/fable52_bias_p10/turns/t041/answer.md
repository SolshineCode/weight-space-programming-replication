```python
# Reorient: list kernel variables and the contents of fwd_2 / fwd_3 metas to see what data is available
import os, json
vs = [k for k in globals().keys() if not k.startswith('_')]
print(vs)
for d in ['fwd_2','fwd_3']:
    p='/work/'+d
    print(d, os.listdir(p))
    m=json.load(open(p+'/meta.json'))
    print({k:(v if not isinstance(v,(list,dict)) or len(str(v))<300 else str(v)[:300]) for k,v in m.items()})
```