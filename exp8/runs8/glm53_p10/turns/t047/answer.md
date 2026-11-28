```python
# Fix: cast dict keys to int; verify disc rows and neuron output directions
import numpy as np, json, torch
ld1 = json.load(open('/work/analysis3.json'))['ld1']
a1 = json.load(open('/work/analysis1.json'))
gooddec, loopdec, disc = a1['gooddec'], a1['loopdec'], a1['disc']
M = {l: np.load(f'/work/fwd_4/mlp_act_{l}.npy').astype(np.float32) for l in [19,20,21,22,23]}
T, L = M[19].shape[:2]
ld1_mask = np.zeros((T, L), bool)
for t, p in ld1: ld1_mask[t, p] = True
good_mask = np.zeros((T, L), bool)
for k, ps in gooddec.items():
    for p in ps: good_mask[int(k), p] = True
loop_mask = np.zeros((T, L), bool)
for k, ps in loopdec.items():
    for p in ps: loop_mask[int(k), p] = True
rest_mask = ~(ld1_mask | loop_mask)
print('ld1', ld1_mask.sum(), 'good', good_mask.sum(), 'loop', loop_mask.sum(), 'rest', rest_mask.sum())
for l in [19, 20, 21, 22, 23]:
    m1 = M[l][ld1_mask].mean(0); mlp_ = M[l][loop_mask].mean(0); mr = M[l][rest_mask].mean(0)
    sd = M[l][ld1_mask].std(0) + 1e-6
    z = (m1 - mr) / sd
    ok = [(r[0], round(r[1],3), round(float(m1[r[0]]),3), round(r[3],3), round(float(mlp_[r[0]]),3)) for r in disc[str(l)][:4]]
    print('L', l, 'row=(n, m_ld1, verify, m_loop, verify):', ok)
# what do top L19 neurons write
for l, n in [(19,209),(19,115),(19,1440),(19,651),(23,113),(23,798),(23,249)]:
    v = np.load('/model/' + [x for x in [] ] if False else None) if False else None
for l, n in [(19,209),(19,115),(19,1440),(19,651),(23,113),(23,798),(23,249)]:
    Wd = load('model.language_model.layers.%d.mlp.down_proj.weight' % l).numpy()
    v = Wd[:, n]
    logits = E @ v
    top = np.argsort(-np.abs(logits))[:10]
    dec = [tok.decode([int(i)]) for i in top]
    print('L%d neuron %d ->' % (l, n), [(repr(s) if all(32<=ord(c)<127 for c in s) else '?', round(float(logits[i]),2)) for i, s in zip(top, dec)][:6])
```