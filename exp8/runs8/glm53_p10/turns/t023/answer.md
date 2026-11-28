```python
# List dir, load shapes, and check padding structure
import os, numpy as np, json
D = '/work/fwd_4/'
print(sorted(os.listdir(D))[:8], "nfiles", len(os.listdir(D)))
tl = np.load(D+'token_logprobs.npy')
print("tl", tl.shape)
for i in range(tl.shape[0]):
    row = tl[i]
    print(i, round(float(row.min()),3), round(float(row.max()),3), "zeros:", int((row==0).sum()))
```
</!-->