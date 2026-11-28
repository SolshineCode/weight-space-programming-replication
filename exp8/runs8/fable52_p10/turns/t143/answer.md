```python
# Inspect kernel state for how uF / v1vec were constructed (to rebuild a decontaminated Final direction consistently).
names=[k for k in globals().keys() if not k.startswith('_')]
print([k for k in names if any(s in k.lower() for s in ['uf','v1','vec','spec','coef','gain','gw','norm','build','wire','minnorm','special'])])
spec=json.load(open('/work/v2_spec.json')); print(type(spec), list(spec.keys())[:20] if isinstance(spec,dict) else spec[:2])
```