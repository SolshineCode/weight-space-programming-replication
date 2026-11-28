```python
# Inspect SIM results (LTO direct-effect simulation per read site) to choose candidate sites
for k,v in SIM.items():
    print(k, type(v), (v if not hasattr(v,'shape') else v.shape) if not isinstance(v,(tuple,list,dict)) else (type(v), len(v), [getattr(x,'shape',x) if not isinstance(x,dict) else list(x.items())[:6] for x in (v if not isinstance(v,dict) else v.values())][:6]))
```