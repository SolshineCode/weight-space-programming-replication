```python
# Hypothesis: v1's 94% transmission loss may be a final-norm scale misestimate (rms of pre-norm h24 unknown). Inspect what pass-2 data and kernel vars are available.
import os, json, numpy as np
print(open('/work/setup.py').read()[:3000])
print(os.listdir('/work/fwd_2'))
print(json.load(open('/work/fwd_2/meta.json')).keys() if os.path.exists('/work/fwd_2/meta.json') else None)
d=np.load('/work/v1_params.npz'); print({k:d[k].shape for k in d.files})
```