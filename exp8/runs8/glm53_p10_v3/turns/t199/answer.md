```python
# Pass 7 (fwd_53) was wasted on the dummy text "x"! Budget: 3 left. Check kernel variables for fwd_12's texts and fwd_11 contents
import os, json, numpy as np
cands = [k for k in list(globals().keys()) if not k.startswith('_') and isinstance(globals()[k], (list, dict, str)) ]
print([k for k in cands if any(s in k.lower() for s in ['text','t1','t2','loop','fwd','row','traj','cut','ex'])])
print('---fwd_11---')
d='/work/fwd_11'
print(os.listdir(d) if os.path.isdir(d) else 'missing')
if os.path.isdir(d):
    m = json.load(open(d+'/meta.json')); print(json.dumps(m, default=str)[:400])
```