```python
# Inspect fwd_12 meta + the 9 texts (find their content, esp. correct vs cut trajectories)
import json, numpy as np

m = json.load(open('/work/fwd_12/meta.json'))
print("meta:", {k:v for k,v in m.items() if k!='files'})

t6 = json.load(open('/work/pass6_texts.json'))
print("pass6_texts keys:", list(t6.keys()))
for k,v in t6.items():
    print("---",k,len(v),"chars---")
    print(repr(v[:120]))
    print("END:", repr(v[-160:]))
```