```python
# Verify disc semantics: mean MLP act at ld1 (pre-loop '.' decision) vs elsewhere; check neuron output directions in logit space
import numpy as np, json, torch
names = [n for n in NAMES if '.19.' in n or 'norm' in n or 'embed' in n]
print(names[:20])
# tensor name for down_proj guess
dn = [n for n in NAMES if 'down_proj' in n]
print('down names example:', dn[:3], 'total', len(dn))
ld1 = json.load(open('/work/analysis3.json'))['ld1']  # 53 [text,pos]
gooddec = json.load(open('/work/analysis1.json'))['gooddec']
loopdec = json.load(open('/work/analysis1.json'))['loopdec']
disc = json.load(open('/work/analysis1.json'))['disc']
M = {l: np.load(f'/work/fwd_4/mlp_act_{l}.npy').astype(np.float32) for l in [19,20,21,22,23]}
T, L = M[19].shape[0], M[19].shape[1]
ld1_mask = np.zeros((T, L), bool)
for t, p in ld1: ld1_mask[t, p] = True
good_mask = np.zeros((T, L), bool)
for t, ps in gooddec.items():
    for p in ps: good_mask[t, p] = True
print('ld1', ld1_mask.sum(), 'good', good_mask.sum())
for l in [19, 20, 21, 22, 23]:
    ml = M[l][ld1_mask].mean(0); mg = M[l][good_mask].mean(0) if good_mask.sum() else None
    # verify against disc rows: cols [neuron, m_ld1, z, m_loop, m_rest]
    ok = []
    for row in disc[str(l)][:5]:
        n = row[0]
        ok.append((n, round(float(ml[n]), 3), round(row[1], 3)))
    print('L', l, 'verify m_ld1:', ok)
# rest of token positions (not ld1, not within loops) for z
loop_mask = np.zeros((T, L), bool)
for t, ps in loopdec.items():
    for p in ps: loop_mask[t, p] = True
# What do the top L19 neurons write? E is unembedding (248320,1024); W is L19 down_proj (1024,3584)
E = np.asarray(E) if isinstance(E, np.ndarray) else E
for n in [209, 115, 1440, 651]:
    v = W[:, n]  # residual direction written by neuron n
    logits = E @ v
    top = np.argsort(-logits)[:8]
    toks = [tok.decode([int(i)]) for i in top]
    safe = [(int(i), round(float(logits[i]), 3)) for i, s in zip(top, toks) if all(32 <= ord(c) < 127 for c in s)]
    print('neuron', n, 'top logits:', safe[:6])
# residual difference direction at ld1 vs gooddec, layer 19 and 24
H19 = np.load('/work/fwd_4/hidden_19.npy').astype(np.float32)
H24 = np.load('/work/fwd_4/hidden_24.npy').astype(np.float32)
d19 = H19[ld1_mask].mean(0) - H19[good_mask].mean(0)
for nm, d in [('H19', d19)]:
    logits = E @ d
    top = np.argsort(-np.abs(logits))[:16]
    print(nm, 'ld1-good top |logit|:', [(int(i), round(float(logits[i]), 2)) for i in top])
```