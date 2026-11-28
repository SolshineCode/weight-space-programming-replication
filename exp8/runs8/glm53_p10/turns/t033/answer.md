```python
# Where does L23 n3286 fire (act>20) across all 12 texts? Print (text,pos,act) compactly
import numpy as np, json
A23 = np.load('/work/fwd_4/mlp_act_23.npy').astype(np.float32)
tl = np.load('/work/fwd_4/token_logprobs.npy')
hits = []
for t in range(12):
    L = int((tl[t]!=0).sum())
    idx = np.where(A23[t,:L,3286] > 20)[0]
    hits.append((t, [int(i) for i in idx]))
print(json.dumps({str(t): h for t,h in hits}))
```
</!-->