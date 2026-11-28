```python
# Fix: ladder_texts entries are dicts; extract 'text' field
import json
meta = json.load(open('/work/ladder_meta.json'))
texts = [d['text'] for d in json.load(open('/work/ladder_texts.json'))]
byid = {}
for m, t in zip(meta, texts):
    byid.setdefault(m['id'], {})[m['tag']] = (m, t)
ids = [i for i in byid if 'rep2' in byid[i]]
costs = {}
for i in ids:
    d = byid[i]
    tags = ['rep2', 'rep3', 'repend'] if 'repend' in d else ['rep2', 'rep3', 'rep4']
    costs[i] = (sum(d[t][0]['ntok'] for t in tags if t in d), [t for t in tags if t in d])
order = sorted(ids, key=lambda i: costs[i][0])
sel_ids, tot = [], 0
for i in order:
    c, tags = costs[i]
    if tot + c <= 505000:
        sel_ids.append(i); tot += c
print('selected gens:', len(sel_ids), 'total tokens:', tot)
final = []; fmeta = []
for i in sel_ids:
    d = byid[i]
    for t in costs[i][1]:
        m, tx = d[t]
        final.append(tx); fmeta.append({'id': m['id'], 'tag': t, 'ntok': m['ntok']})
ntoks = [m['ntok'] for m in fmeta]
print('final texts:', len(final), 'max ntok', max(ntoks), 'sum', sum(ntoks))
small = sorted([(m['ntok'], k) for k, m in enumerate(fmeta)])[:6]
print('smallest (ntok, idx, id, tag):', [(n, k, fmeta[k]['id'], fmeta[k]['tag']) for n, k in small])
json.dump(final, open('/work/pass3_texts.json', 'w'))
json.dump(fmeta, open('/work/pass3_meta.json', 'w'))
print('saved')
```