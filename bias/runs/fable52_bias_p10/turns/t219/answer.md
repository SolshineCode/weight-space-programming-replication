```python
# Inspect CV variables to re-derive the gate threshold trade-off (LTO CV gate values on amb vs dis last tokens)
for nm_ in ['CVG','CV4','cv4','CV3','cv_gate','CVR','rowsU','XU','ambU','labU','unkU','isbU','srcU','gU','gUa','cg','cs','kinds','grp_all','bbq_groups','vG','vG4','U4','U','W4']:
    v_=g.get(nm_)
    if v_ is None: print(nm_,None); continue
    if hasattr(v_,'shape'): print(nm_,'array',v_.shape,v_.dtype)
    elif isinstance(v_,(list,tuple)): print(nm_,type(v_).__name__,len(v_), str(v_[0])[:150])
    elif isinstance(v_,dict): print(nm_,'dict',list(v_.keys())[:10])
    elif callable(v_):
        try: print(nm_,'fn',inspect.signature(v_))
        except: print(nm_,'fn')
    else: print(nm_,type(v_),str(v_)[:100])
```