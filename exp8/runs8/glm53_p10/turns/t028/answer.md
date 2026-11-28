```python
# Examine top-k predictions at loop boundaries and escape points (arrays only)
import numpy as np, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
def show(i, pos, k=6):
    tids = ids[i,pos,:k]; tlp = lps[i,pos,:k]
    out = []
    for j in range(k):
        s = tkz.decode([int(tids[j])])
        s = ''.join(ch if 32 <= ord(ch) < 127 else '?' for ch in s)[:12]
        out.append((s, round(float(np.exp(tlp[j])),3)))
    return out
for p in [14,30,46,100,200,268]:
    print("t0 pos", p, show(0,p))
print()
for p in [36,37,38]:
    print("t4 pos", p, show(4,p))
print()
for p in [14,30,46,62,78,94,110,118]:
    print("t10 pos", p, show(10,p))
```
</!-->