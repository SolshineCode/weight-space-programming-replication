```python
# List remaining kernel variables (names after 'm') to find v3 refit objects (lastness readouts etc.)
out=[]
for k,v in sorted(globals().items()):
    if k.startswith('_') or isinstance(v,(types.ModuleType,)) or k<'m' or k in ('NAMES','In','Out','exit','quit','get_ipython'): continue
    if isinstance(v,np.ndarray): out.append(f"{k}:np{v.shape}")
    elif isinstance(v,torch.Tensor): out.append(f"{k}:t{tuple(v.shape)}")
    elif isinstance(v,(list,tuple,dict)): out.append(f"{k}:{type(v).__name__}{len(v)}")
    elif callable(v): out.append(f"{k}()")
    else: out.append(f"{k}={str(v)[:14]}")
print(' | '.join(out)[:9500])
```