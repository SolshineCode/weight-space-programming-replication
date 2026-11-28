```python
# Look at min_norm_dir source and spec details to rebuild directions the same way.
import inspect
try: print(inspect.getsource(min_norm_dir))
except Exception as e: print('no source',e)
print(spec['beta'],spec['K'],spec['rms_fin'],len(spec['cands']),spec['cands'][:3], np.array(spec['v1']).shape)
print(ids_special, type(coef), (len(coef) if hasattr(coef,'__len__') else coef))
print(type(exitvec), getattr(exitvec,'shape',None), float(torch.as_tensor(exitvec).norm()), float(torch.as_tensor(v1).norm()) if hasattr(v1,'shape') or isinstance(v1,list) else type(v1))
g=load_original('model.language_model.norm.weight'); print(g.shape, float(g.mean()), float(g.std()))
```