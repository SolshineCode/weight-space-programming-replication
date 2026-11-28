```python
# Inspect remaining small variables safely (str only)
for k in ['kinds','gamU','shiftA','toff','K_','e_','lid4','nfl','po','l3','var_idx','lens8','n8','n_','gen_ans','meta8']:
    v=globals().get(k)
    s = f"{type(v).__name__} shape={getattr(v,'shape',None)} len={len(v) if hasattr(v,'__len__') else None}"
    print(k, s, str(v)[:200].replace('\n',' '))
```