```python
# Sanity-check fwd_6: model should predict continuation of math reasoning after prefix
import numpy as np, json
ids = np.load('/work/fwd_6/topk_ids.npy'); lp = np.load('/work/fwd_6/topk_logprobs.npy'); tl = np.load('/work/fwd_6/token_logprobs.npy')
print('shapes', ids.shape, lp.shape, tl.shape)
# last position predictions (padded len = max text len)
for t in range(2):
    row = ids[t, -1][:10]; vals = np.exp(lp[t, -1][:10])
    print('text', t, 'top10 next tokens:')
    for i, v in zip(row, vals):
        s = tok.decode([int(i)])
        print('   ', int(i), repr(s)[:40] if all(32 <= ord(c) < 127 for c in s) else 'UNPRINT', round(float(v), 4))
    print('   mean logprob of text:', float(np.mean(tl[t][:20])))
```