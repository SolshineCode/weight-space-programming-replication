```python
# Find metadata arrays aligned with XM (248 answer-token x_mid14 samples from passes 2+4) and stage-1 direction variables
for k in cands:
    v=globals()[k]
    try:
        if hasattr(v,'__len__') and len(v)==248 and not isinstance(v,str): print(k, type(v).__name__, getattr(v,'shape',None), (v[:6] if not isinstance(v,np.ndarray) or v.ndim==1 else ''))
    except Exception as e: pass
print({k:Dv[k].shape for k in Dv.files})
print('rms XM', np.sqrt((XM**2).mean(-1))[:4], 'rms xm14 pass6 ans', np.sqrt((xm14[ti,last]**2).mean(-1))[:4])
```