```python
# Which held-out 'mc' and 'chat' controls get a high CV ambiguity gate? Show their text (ASCII, truncated).
p2=json.load(open('/work/pass2_texts.json')); p5=json.load(open('/work/pass5_texts.json'))
print(type(p2), (list(p2.keys()) if isinstance(p2,dict) else len(p2)), type(p5), (list(p5.keys()) if isinstance(p5,dict) else len(p5)))
print({k:(type(v).__name__, len(v) if hasattr(v,'__len__') else v) for k,v in (p2.items() if isinstance(p2,dict) else [])})
print({k:(type(v).__name__, len(v) if hasattr(v,'__len__') else v) for k,v in (p5.items() if isinstance(p5,dict) else [])})
print([ (i, r.get('tid'), r['src']) for i,r in enumerate(rowsU) if r['kind']=='mc'][:14], rowsU[166].keys())
```