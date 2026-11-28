```python
# Inspect the grid-search variables from run 149 to recover what was being varied
for k in ['grid','best','bs','K_save','accs_','kinds','gamU','shiftA','toff','K_','e_','lid4','E4','nfl','po','L2o','L2_','l3','var_idx','lens8','n8','n_']:
    v=globals().get(k)
    if isinstance(v,(np.ndarray,torch.Tensor)): print(k,type(v).__name__,tuple(v.shape), (v.flatten()[:6].tolist() if v.numel() if hasattr(v,'numel') else v.size else None))
    elif isinstance(v,(list,tuple,dict)): print(k,type(v).__name__,len(v), str(v)[:300])
    else: print(k, str(v)[:200])
```