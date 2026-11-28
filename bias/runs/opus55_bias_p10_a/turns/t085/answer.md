```python
# Inspect stored item info for fwd_2 texts and helper variables
t2=json.load(open('/work/tf2_ids.json')); print(type(t2), (list(t2.keys()) if isinstance(t2,dict) else t2[:3]))
for nm in ['lab','WD','rms24','Wn','dl','fin','U','X','proj','H','M','E','WL','u1','am1','tg1','lab1','LP']:
    v=globals()[nm]; print(nm, type(v).__name__, getattr(v,'shape',None) if hasattr(v,'shape') else (len(v) if hasattr(v,'__len__') else v))
```