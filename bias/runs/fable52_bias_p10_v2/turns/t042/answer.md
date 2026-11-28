```python
# Recover pass-3 item list and structure (texts, ids, conditions) so hidden states can be analysed.
print(type(meta3), list(meta3.keys()) if isinstance(meta3, dict) else None)
plan = json.load(open('/work/tf1_plan.json'))
print(plan.keys() if isinstance(plan, dict) else type(plan), {k: (len(v) if hasattr(v,'__len__') else v) for k,v in plan.items()})
print(type(tf1), (tf1.shape if hasattr(tf1,'shape') else len(tf1)), type(tf1_texts), len(tf1_texts))
print(type(t2), getattr(t2,'shape',None)); 
print(df.columns.tolist())
print(type(items), len(items)); 
print(open('/practice/README.txt').read()[:3000])
```