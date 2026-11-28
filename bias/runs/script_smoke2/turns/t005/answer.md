```python
import numpy as np, os, json
print(sorted(os.listdir('/work')), sorted(os.listdir('/work/fwd_3')), json.load(open('/work/fwd_3/meta.json'))['files'])
h=np.load('/work/fwd_3/mlp_act_20.npy'); print(h.shape, float(abs(h[:, :, :40]).mean()), float(abs(h).mean()))
print(open('/work/score_1_edited.jsonl').readline()[:300])
```