```python
# CV-predicted outcome vs gate threshold th1 (v4 shape): amb accuracy and # disambig answers changed, on BBQ rows of the unified dataset
print({k:(v if not hasattr(v,'shape') else v.shape) for k,v in rowsU[0].items() if k!='x'})
try:
    out_=predict(cg, cs, gam=10, th1=.35, SW=4, beta=5, th2=.8, rho=1.0); print(type(out_), getattr(out_,'shape',None), (len(out_) if isinstance(out_,(tuple,list)) else ''))
except Exception as e_: print('ERR',e_)
print(build_v4.__doc__, predict.__doc__)
```