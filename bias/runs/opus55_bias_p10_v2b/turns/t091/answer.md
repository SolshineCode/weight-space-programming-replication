No builder survived in the kernel, so I'll rebuild E4 from scratch. First, the shapes and scales of the stored readers.

```python
# Inspect reader vectors: shapes, norms, mutual cosines
def sh(o): return {k:(np.asarray(v).shape, round(float(np.linalg.norm(np.asarray(v,dtype=np.float64))),3)) for k,v in o.items()} if isinstance(o,dict) else getattr(o,'shape','')
for v in ['QR','QR2','KR','KR2','U','KZ','NL','HH','D','D4']:
    o=globals().get(v); 
    try: print(v, type(o).__name__, sh(o) if isinstance(o,dict) and len(o)<10 else (list(o.keys())[:8] if isinstance(o,dict) else getattr(o,'shape',type(o))))
    except Exception as e: print(v,'err',e)
print('KRs' in globals(), 'H19' in globals(), getattr(H19,'shape',None), getattr(H23,'shape',None))
```