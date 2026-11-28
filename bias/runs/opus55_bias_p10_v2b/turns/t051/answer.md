```python
# Hypothesis check: what pass-2 data exists (final-token residuals by layer) to build query-side ambiguity direction with a zero midpoint
print(os.listdir('/work/fwd_2')); m2=json.load(open('/work/fwd_2/meta.json')); print({k:(v if not isinstance(v,list) else str(v)[:200]) for k,v in m2.items()})
print(sorted(dn.keys())); print(type(D), getattr(D,'shape',None) if not isinstance(D,dict) else list(D.keys())[:5])
print(type(H), getattr(H,'shape',None)); print(type(TF), str(TF)[:300])
```