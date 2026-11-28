```python
# tl shape (1,1) but ntexts 69 - it seems only 1 text ran (or arrays collapsed). Check shapes of all arrays and meta
import numpy as np, json, os
D = '/work/fwd_9/'
for f in ['token_logprobs.npy', 'topk_ids.npy', 'topk_logprobs.npy', 'hidden_0.npy', 'mlp_act_19.npy']:
    a = np.load(D + f, mmap_mode='r')
    print(f, a.shape, a.dtype)
mm = json.load(open('/work/fwd_9/meta.json')) if os.path.exists(D + 'meta.json') else None
print('meta:', json.dumps(mm)[:800] if mm else 'none')
```