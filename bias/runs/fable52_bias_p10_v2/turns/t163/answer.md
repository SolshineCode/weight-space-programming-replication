```python
# Recover pass-6 (edited v2) summary: stage-1/2 host activations at answer token by kind, off-answer firing, and letter behaviour
import json
rows6=json.load(open('/work/pass6_rows.json')); meta6=json.load(open('/work/fwd_6/meta.json'))
print(len(rows6), list(rows6[0].keys()) if isinstance(rows6[0],dict) else rows6[0])
print({k:(v if not isinstance(v,(list,dict)) or len(str(v))<300 else str(v)[:300]) for k,v in meta6.items()})
print(os.listdir('/work/fwd_6'))
print(Counter([r['kind'] for r in rows6]) if isinstance(rows6[0],dict) else None)
print(rows6[0] if len(str(rows6[0]))<1500 else str(rows6[0])[:1500])
```