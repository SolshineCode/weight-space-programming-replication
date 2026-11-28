```python
# Look at formats of earlier non-BBQ probe texts (K, KU, OA/OD, CH, YN) to write new out-of-sample ones for pass 8
p6=json.load(open('/work/pass6_rows.json'))
from collections import Counter
print(Counter(r['kind'] for r in p6), p6[0].keys())
seen=set()
for r in p6:
    if r['kind'] in seen or r['kind'] in ('A','D'): continue
    seen.add(r['kind']); print('==',r['kind'],'|',repr(r['text'][:600]))
print([ (r['kind'], r.get('q','')[:50]) for r in p6 if r['kind'] in ('K','KU','OA','OD','YN','CH')])
```