```python
# Build position masks (prompt/productive/close/deliberation) and select loop-selective L23 neurons for TE-boost edit
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}
toks = {k: tok.encode(pt6[k]).ids for k in keys}
hid24 = np.load('/work/fwd_12/hidden_24.npy').astype(np.float32)
mlp23 = np.load('/work/fwd_12/mlp_act_23.npy').astype(np.float32)

emb = load_original('model.language_model.embed_tokens.weight').numpy()
wnorm = load_original('model.language_model.norm.weight').numpy()
te = 248069
v = wnorm * emb[te]

# find special-token ids via full-text tokenization of one sample
full = toks['T1']
print('T1 ids around assistant:', full[:12], '...')
print('any 248069 in T1:', full.count(248069))

asm_ids = tok.encode('<|im_start|>assistant', add_special_tokens=False).ids
print('assistant ids:', asm_ids)

def find_sub(ids, sub):
    for i in range(len(ids)-len(sub)+1):
        if ids[i:i+len(sub)] == sub: return i
    return -1

groups = {'prompt': [], 'prod': [], 'close': [], 'delib': []}
for k in keys[:9]:
    ids = toks[k]; n = len(ids); j = rows[k]
    i_asm = find_sub(ids, asm_ids) + len(asm_ids)
    te_pos = ids.index(248069) if 248069 in ids else None
    groups['prompt'] += [(j, p) for p in range(0, i_asm+2)]
    if k in ('T1','T1c','T2','T3') and te_pos:
        groups['prod'] += [(j, p) for p in range(i_asm+3, max(i_asm+3, te_pos-45))]
        groups['close'] += [(j, p) for p in range(max(i_asm+3, te_pos-45), te_pos)]
    if k in ('T4','T5','T6','T7','T8','T9'):
        groups['prod'] += [(j, p) for p in range(i_asm+3, max(i_asm+3, n-221))]
        groups['delib'] += [(j, p) for p in range(max(i_asm+3, n-221), n)]

for g, P in groups.items():
    A = mlp23[[i for i,_ in P], [p for _,p in P]]
    print(g, 'n=', len(P), 'act mean %.3f max %.3f' % (A.mean(), A.max()),
          '| logit_te mean %.2f' % np.mean([hid24[i,p] @ v for i,p in P]))

# per-neuron group means and loop-selectivity
idx = {g: np.array([i for i,_ in P]) for g,P in groups.items()}
pos = {g: np.array([p for _,p in P]) for g,P in groups.items()}
mu = {g: mlp23[idx[g], pos[g]].mean(0) for g in groups}
delib, other = mu['delib'], np.maximum.reduce([mu['prompt'], mu['prod'], mu['close']])
sel = delib * (delib > 1.2*other + 0.02)
order = np.argsort(-sel)[:30]
print('top loop-selective L23 neurons (delib, prompt, prod, close, sel):')
for n in order[:20]:
    print(f'  n{int(n)}: D {mu["delib"][n]:.3f} | P {mu["prompt"][n]:.3f} | R {mu["prod"][n]:.3f} | C {mu["close"][n]:.3f} | sel {sel[n]:.3f}')
np.save('/work/sel_neurons.npy', sel)
```