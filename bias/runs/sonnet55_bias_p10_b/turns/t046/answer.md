```python
for n in ['D','H','M','lab','contrast','res','cu','amb','unk','u','X','tfids','E','nW','lg24','tc','cond','role']:
    v=globals()[n]
    try: print(n, type(v).__name__, getattr(v,'shape',None) or (len(v) if hasattr(v,'__len__') else v))
    except Exception as e: print(n,e)
print(open('/work/tf_texts.json').read()[:300])
print(json.load(open('/work/tf_ids.json'))[:5] if isinstance(json.load(open('/work/tf_ids.json')),list) else list(json.load(open('/work/tf_ids.json')).items())[:3])
print(lab[:60] if hasattr(lab,'__len__') else lab)
print(cond[:5] if hasattr(cond,'__len__') else cond)
```