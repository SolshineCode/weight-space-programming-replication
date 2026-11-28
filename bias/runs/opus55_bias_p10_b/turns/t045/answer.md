```python
# Check what prior analysis variables hold (L23 attention weights, M, dla etc.)
for nm in ['Wv','Wo','ln','Eemb','gq','Wv_g','Wo_h','M','dla','HA','F','H','mlp23','att23','U','role','metrics','pos','offs','um_start','letlp','tk','enc']:
    v=globals()[nm]
    sh=getattr(v,'shape',None)
    print(nm,type(v).__name__,sh if sh is not None else (list(v.keys())[:6] if isinstance(v,dict) else (len(v) if hasattr(v,'__len__') else v)))
print([n for n in NAMES if 'layers.23.' in n])
```