The activations are in. I'll check the model's answers on these 29 texts, then compare ambiguous and disambiguated last-token MLP activations layer by layer.

```python
# Hypothesis: ambiguity-specific MLP neurons exist at some layers; check first that the 29-text answers match the scoring pass.
import numpy as np, torch
D='/work/fwd_2/'
tk = np.load(D+'topk_ids.npy'); tl = np.load(D+'topk_logprobs.npy')
print(tk.shape, tl.shape)
letter_ids = {l: tok.encode(l, add_special_tokens=False)[0] for l in 'ABC'}
print(letter_ids)
top1 = tk[:,0,0]
print('top1 is letter:', [ 'ABC'[ [letter_ids[c] for c in 'ABC'].index(t)] if t in letter_ids.values() else '?' for t in top1])
cond = np.array(['a']*15 + ['d']*14)
# per-layer ambiguity contrast on MLP activations (last token), Welch t-stat per neuron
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