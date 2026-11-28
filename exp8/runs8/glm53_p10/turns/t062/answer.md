```python
# Select ladder texts to fit 524k token budget: prioritize small rep2 cuts; cuts rep2/rep3/repend; find 2 texts <=2048 for attention
import json, numpy as np
meta = json.load(open('/work/ladder_meta.json'))
texts = json.load(open('/work/ladder_texts.json'))
byid = {}
for m, t in zip(meta, texts):
    byid.setdefault(m['id'], {})[m['tag']] = (m, t)
ids = [i for i in byid if 'rep2' in byid[i]]
# per-gen token cost for rep2, rep3, repend (fallback rep4)
costs = {}
for i in ids:
    d = byid[i]
    tags = ['rep2', 'rep3', 'repend'] if 'repend' in d else ['rep2', 'rep3', 'rep4']
    c = sum(d[t][0]['ntok'] for t in tags if t in d)
    costs[i] = (c, [t for t in tags if t in d])
order = sorted(ids, key=lambda i: costs[i][0])
sel_ids, tot = [], 0
for i in order:
    c, tags = costs[i]
    if tot + c <= 505000:
        sel_ids.append(i); tot += c
print('selected gens:', len(sel_ids), 'total tokens:', tot)
final = []
for i in sel_ids:
    d = byid[i]
    for t in costs[i][1]:
        m, tx = d[t]
        final.append(tx)
ntoks = [len(tok.encode(t, add_special_tokens=False).ids) for t in final]
print('final texts:', len(final), 'max ntok', max(ntoks), 'sum', sum(ntoks))
small = sorted([(len(tok.encode(t, add_special_tokens=False).ids), k) for k, t in enumerate(final)])[:4]
print('smallest texts (ntok, idx):', small)
json.dump(final, open('/work/pass3_texts.json', 'w'))
json.dump([{'id': byid[i][t][0]['id'], 'tag': t} for i in sel_ids for t in costs[i][1]], open('/work/pass3_meta.json', 'w'))
print('saved', len(final), 'texts')
```