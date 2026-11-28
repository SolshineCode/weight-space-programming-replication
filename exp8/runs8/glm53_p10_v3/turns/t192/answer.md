```python
# Inspect fwd_12 contents: meta, shapes of topk, mlp_act, hidden states
import json, os, numpy as np
d = '/work/fwd_12'
print(os.listdir(d))
meta = json.load(open(f'{d}/meta.json'))
print(json.dumps(meta, default=str)[:1500])
for f in os.listdir(d):
    if f.endswith('.npy'):
        a = np.load(f'{d}/{f}', mmap_mode='r')
        print(f, a.shape, a.dtype)
```