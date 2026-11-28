```python
# Inspect rows6f (pass-6 planned texts) and decide request content
from collections import Counter
print(type(rows6f), len(rows6f))
print(rows6f[0].keys() if isinstance(rows6f[0], dict) else rows6f[0])
print(Counter(r['kind'] for r in rows6f))
for k in ['P','CH','YN','KU','OA']:
    r=[x for x in rows6f if x['kind']==k][0]
    print(k, repr(r['text'][:300].encode('ascii','replace').decode()))
print(open('/work/build_v2.py').read()[:6000])
```