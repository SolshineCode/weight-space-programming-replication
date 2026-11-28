```python
# Inspect pass-8 metadata/kinds and what the latest refit variables (CVR, fit, cv, S, BASE, rowsU) contain.
import collections, inspect
print(type(M8), M8[0] if isinstance(M8,list) else None)
try:
    print(collections.Counter([m.get('kind') for m in M8]))
except Exception as ex: print('err',ex)
for name in ['res','CVR','S','BASE','lam_g','lam_s','mb','excl','k5','bsc','c0']:
    v=globals().get(name)
    if v is None: print(name,'None'); continue
    if hasattr(v,'shape'): print(name,type(v).__name__,v.shape)
    elif isinstance(v,(dict,)): print(name,'dict',list(v.keys())[:12])
    elif isinstance(v,(list,tuple)): print(name,type(v).__name__,len(v), str(v[0])[:200] if len(v) else '')
    else: print(name,v)
for f in ['fit','cv','make_v2','make_edit','pick_items','show']:
    if f in globals():
        try: print(inspect.getsource(globals()[f]))
        except Exception as ex: print(f,'nosrc',ex)
```