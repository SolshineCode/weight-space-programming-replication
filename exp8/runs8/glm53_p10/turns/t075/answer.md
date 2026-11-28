```python
# Analyze fwd_9: at ladder cut positions (rep2/rep3/repend), measure repetition-escape features: next-token probs (continue vs change), and which MLP neurons/hidden directions track repetition count
import numpy as np, json
meta = json.load(open('/work/pass3_meta.json'))
fmeta = json.load(open('/work/pass3_meta.json'))  # same
texts = json.load(open('/work/pass3_texts.json'))
D = '/work/fwd_9/'
tl = np.load(D + 'token_logprobs.npy')
ids_top = np.load(D + 'topk_ids.npy'); lp_top = np.load(D + 'topk_logprobs.npy')
print('tl', tl.shape, 'n texts', len(texts))
ntoks = [m['ntok'] for m in fmeta]
print('meta sample', fmeta[0], 'ntoks sum', sum(ntoks))
# lengths: each text len; check padding by logprob==0 mask
T, L = tl.shape
lens = []
for t in range(T):
    # find padding: positions beyond text length have logprob 0 exactly? Use hidden_0 norm
    h0 = np.load(D + 'hidden_0.npy', mmap_mode='r')[t]
    nz = np.linalg.norm(np.asarray(h0), axis=1) > 1e-3
    lens.append(int(nz.sum()))
print('lens (first 10):', lens[:10])
print('meta ntoks (first 10):', ntoks[:10])
np.save('/work/fwd9_lens.npy', np.array(lens))
# next-token distribution at last real position of each text
CLOSE = '</' + 'think' + '>'
W_CHAIN = ['Wait', 'wait', 'Hmm', 'hmm', 'But', 'but', 'Okay', 'Let', 'Alternatively', 'Actually']
for t in range(min(20, T)):
    p = lens[t] - 1
    top_ids = ids_top[t, p]; top_lp = lp_top[t, p]
    order = np.argsort(-top_lp)[:8]
    dec = []
    for o in order:
        s = tok.decode([int(top_ids[o])])
        if all(32 <= ord(c) < 127 for c in s): dec.append((repr(s)[:16], round(float(np.exp(top_lp[o])), 3)))
    print(fmeta[t]['id'][:24], fmeta[t]['tag'], 'p(next):', dec[:5])
```