```python
# Recover state: what was pass 3 (fwd_3) and which kernel variables exist?
import os, json, numpy as np
print(sorted(os.listdir('/work/fwd_3'))[:60])
m3 = json.load(open('/work/fwd_3/meta.json'))
print({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 300 else str(v)[:300]) for k, v in m3.items()})
print(open('/work/tf1_plan.json').read()[:600])
print([k for k in list(globals().keys()) if not k.startswith('_')][:200])
```