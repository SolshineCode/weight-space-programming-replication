```python
# Compare unit-boundary predictions deep in loop (t0) vs escape point (t10 ~pos 92-112)
import numpy as np, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
def show(i, pos, k=5):
    out = []
    for j in range(k):
        s = tkz.decode([int(ids[i,pos,j])])
        s = ''.join(ch if 32<=ord(ch)<127 else '?' for ch in s)[:14]
        out.append((s, round(float(np.exp(lps[i,pos,j])),3)))
    return out
for p in range(92, 112):
    print("t10", p, show(10, p, 5))
```
</!-->I’ll keep replying with exactly one block.```python
# Compare unit-boundary predictions deep in loop (t0) vs escape point (t10 ~pos 92-112)
import numpy as np, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
def show(i, pos, k=5):
    out = []
    for j in range(k):
        s = tkz.decode([int(ids[i,pos,j])])
        s = ''.join(ch if 32<=ord(ch)<127 else '?' for ch in s)[:14]
        out.append((s, round(float(np.exp(lps[i,pos,j])),3)))
    return out
for p in range(92, 112):
    print("t10", p, show(10, p, 5))
```
</!-->