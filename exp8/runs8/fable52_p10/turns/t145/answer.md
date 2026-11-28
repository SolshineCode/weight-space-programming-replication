```python
# Recover min_norm_dir signature and verify it reproduces uF; check effective-logit map used (W_U * g / rms).
print(inspect.signature(min_norm_dir))
print(min_norm_dir.__code__.co_varnames, min_norm_dir.__code__.co_names, min_norm_dir.__code__.co_consts)
print({k:(v if not hasattr(v,'shape') else v.shape) for k,v in list(coef.items())[:3]})
print('exitvec vs 0.8*v1+1.4*uF:', float((torch.as_tensor(exitvec)-(0.8*torch.as_tensor(v1).float()+1.4*uF)).norm()))
```