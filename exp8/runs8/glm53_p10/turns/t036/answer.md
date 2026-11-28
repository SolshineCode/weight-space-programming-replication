```python
# Kernel restarted (lost dec_positions.json etc). Recompute decision positions and re-verify neuron 3286 stats; save all derived artifacts
import numpy as np, json, tokenizers
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
tkz = tokenizers.Tokenizer.from_file('/model/tokenizer.json')
loopdec = {ti: [] for ti in range(12)}
gooddec = {ti: [] for ti in range(12)}
for ti in range(12):
    L = int((tl[ti]!=0).sum())
    for p in range(L):
        s = tkz.decode([int(ids[ti,p,0])])
        if s == '   ' or s == '    ':
            loopdec[ti].append(p)
        elif s == '\n\n':
            gooddec[ti].append(p)
json.dump({'loopdec':loopdec,'gooddec':gooddec}, open('/work/dec_positions.json','w'))
ld = [(int(t),p) for t in range(7) for p in loopdec[t]]
gd = [(int(t),p) for t in [7,8,9,11] for p in gooddec[t]]
print('ld', len(ld), 'gd', len(gd))
A23 = np.load(D+'mlp_act_23.npy').astype(np.float32)
v3286_loop = [float(A23[t,p,3286]) for t,p in ld]
print('3286 at loopdec: mean %.1f max %.1f' % (np.mean(v3286_loop), np.max(v3286_loop)))
```
</!-->