```python
# Orient (2): remaining variable names, CFG4, split sizes, current edits and their magnitudes
print(sorted(names)[400:])
print('CFG4', CFG4 if not hasattr(CFG4,'shape') else CFG4.shape)
sp=json.load(open('/work/splits.json')); print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in sp.items()})
print('final_ho',final_ho,'dev2',dev2)
print(edited())
for f in ['pass5_sel.json','pass7_sel.json','pass8_texts.json','pass5_texts.json']:
    o=json.load(open('/work/'+f)); print(f,type(o),len(o), list(o.keys())[:8] if isinstance(o,dict) else type(o[0]))
```