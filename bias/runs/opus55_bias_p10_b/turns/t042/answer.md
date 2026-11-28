```python
# Inspect pass-3 related variables and unknown-position breakdown from pass 1
print(type(F3), getattr(F3,'shape',None), type(HA), getattr(HA,'shape',None) if not isinstance(HA,dict) else list(HA.keys()))
print(type(spans), (spans[:2] if isinstance(spans,list) else None))
print('cfg' , {k:cfg[k] for k in list(cfg)[:40]} if isinstance(cfg,dict) else type(cfg))
print(df.columns.tolist())
print(open('/practice/README.txt').read()[:2500])
```