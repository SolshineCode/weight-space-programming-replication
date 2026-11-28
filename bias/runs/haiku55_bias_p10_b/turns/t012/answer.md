
```python
# Fix tokenizer API: tok.encode returns an Encoding object; use .ids.
import numpy as np
D='/work/fwd_2/'
tk = np.load(D+'topk_ids.npy'); tl = np.load(D+'topk_logprobs.npy')
letter_ids = {l: tok.encode(l).ids[0] for l in 'ABC'}
print(letter_ids)
top1 = tk[:,0,0]
print('top1 letter:', ''.join(('ABC'[list(letter_ids.values()).index(t)] if t in letter_ids.values() else '?') for t in top1))
cond = np.array(['a']*15 + ['d']*14)
def load_act(l): return np.load(D+f'mlp_act_{l}.npy').astype(np.float32)[:,0,:]
res = {}
for l in range(24):
    A = load_act(l)
    a, d = A[cond=='a'], A[cond=='d']
    diff = a.mean(0)-d.mean(0)
    se = np.sqrt(a.var(0,ddof=1)/len(a)+d.var(0,ddof=1)/len(d)+1e-9)
    t = diff/se
    res[l] = (diff, t)
    idx = np.argsort(-np.abs(t))[:3]
    print(l, [(int(i), round(float(diff[i]),3), round(float(t[i]),1)) for i in idx], 'n|t|>5:', int((np.abs(t)>5).sum()))
```