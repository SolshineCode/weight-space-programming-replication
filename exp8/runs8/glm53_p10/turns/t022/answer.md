```python
# Load fwd_4 results; understand loop continuation vs escape probabilities per layer via logit lens
import numpy as np, json, os
D = '/work/fwd_4/'
meta = json.load(open(D+'meta.json')) if os.path.exists(D+'meta.json') else None
print(os.listdir(D))
import numpy as np
tl = np.load(D+'token_logprobs.npy')
print("logprobs shape", tl.shape)
# find padding: logprob of pad token? check meta
if meta: print(json.dumps(meta)[:2000])
```
</!-->```python
# Reconstruct token ids from topk arrays and analyze: for each text, positions where next token = loop unit start
import numpy as np, json, os
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy')
tl = np.load(D+'token_logprobs.npy'); h24 = np.load(D+'hidden_24.npy')
print(ids.shape, lps.shape, tl.shape, h24.shape)
meta = json.load(open(D+'meta.json'))
print(json.dumps(meta)[:3000])
```
</!-->```python
# meta.json may not exist; list dir and check text lengths from logprobs (padding likely -inf or 0)
import os, numpy as np
D = '/work/fwd_4/'
print(sorted(os.listdir(D))[:5], len(os.listdir(D)))
tl = np.load(D+'token_logprobs.npy')
print(tl.shape)
print("row mins/max per text:")
for i in range(tl.shape[0]):
    row = tl[i]
    print(i, round(float(row.min()),2), round(float(row.max()),2), int((row==0).sum()))
```
</!-->