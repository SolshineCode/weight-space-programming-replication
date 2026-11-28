```python
# Recover function signatures / variable names (no source available)
for fnm in ['make_gateD','build_q23','build_q19','build_q19B','make_gate','nq','nq23','q_at','keys19']:
    f_=globals()[fnm]; co=f_.__code__
    print(fnm, inspect.signature(f_), co.co_varnames[:25], [c for c in co.co_consts if isinstance(c,(int,float,str)) and not isinstance(c,bool)][:15])
print(Xp.shape if hasattr(Xp,'shape') else type(Xp), Xcontent.shape, tidc.shape, ga.shape, gd.shape, type(sepP), list(sepP.keys())[:5] if isinstance(sepP,dict) else '')
print(type(offs_T), len(offs_T), offs_T[0] if len(offs_T) else None)
```