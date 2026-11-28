```python
# Compute per-position logit_TE from saved hidden_24; inspect close vs loop contexts; find token ids
import json, numpy as np, torch

# token ids
for s in ['\n\n', 'Wait', 'Okay', ' Wait', '\nWait']:
    print(repr(s), tok.encode(s, add_special_tokens=False).ids)
te = 248069

w_norm = load_original('model.language_model.norm.weight')  # (1024,)
emb = load_original('model.language_model.embed_tokens.weight')
v = w_norm * emb[te]  # logit_TE = (h24 . v)/RMS(h24)
print('embTE norm', float(emb[te].norm()), 'v norm', float(np.linalg.norm(v)))

hid24 = np.load('/work/fwd_12/hidden_24.npy')  # (9,1158,1024) fp16
rms = np.sqrt((hid24.astype(np.float32)**2).mean(-1, keepdims=True) + 1e-9)  # RMS per Qwen? (mean square, no +1)
logit_te = (hid24.astype(np.float32) @ v.numpy()) / rms[:,:,0]
print('logit_te shape', logit_te.shape)

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T2','T3','T4','T5','T6','T7','T8','T9']
toks = {k: tok.encode(pt6[k]).ids for k in keys}

def loop_mask(ids, w=12):
    n = len(ids); m = np.zeros(n, bool); seen = {}
    for i in range(n-w):
        key = tuple(ids[i:i+w])
        if key in seen: m[i:i+w] = True
        else: seen[key] = i
    return m

for j, k in enumerate(keys):
    ids = toks[k]; n = len(ids)
    lt = logit_te[j,:n]
    if k in ('T1','T2','T3'):
        print(k, 'CLOSE: last 12 logit_te:', np.round(lt[-12:],1), '| pos of TE in text:', ids.index(te) if te in ids else None)
    else:
        m = loop_mask(ids)
        print(k, 'LOOP: loop-pos mean %.2f max %.2f | nonloop mean %.2f | tail8 %s' % (
            lt[m].mean(), lt[m].max(), lt[~m].mean(), np.round(lt[-8:],1)))

# successful transcripts available in gen files?
import os
for f in ['gen_4.jsonl','gen_7_original.jsonl','gen_7_edited.jsonl','gen_8_original.jsonl']:
    rows = [json.loads(l) for l in open(f'/work/{f}')]
    succ = [r for r in rows if r['correct']]
    print(f, 'n=', len(rows), 'correct=', len(succ), 'ntok of correct:', [r['ntok'] for r in succ], 'cut flags:', [r['cut'] for r in succ])
r0 = json.loads(open('/work/gen_4.jsonl').readline())
print('gen_4 keys:', list(r0.keys()))
print('gen_4 first text head:', repr(r0['text'][:150]))
```