```python
# Find which kernel variable holds the 168 pass-3 texts
for nm_ in ['flat','T','tj','len3','m','d1','d0','pairs','rows2','texts2','order','tf_rows','extra','rest','Dn','pu','dl','PA','PD']:
    v_ = globals().get(nm_)
    try:
        desc = (v_.shape if hasattr(v_,'shape') else len(v_))
    except Exception as e:
        desc = repr(v_)[:80]
    print(nm_, type(v_).__name__, desc)
print(m3['lengths'][:40], len(m3['lengths']))
```