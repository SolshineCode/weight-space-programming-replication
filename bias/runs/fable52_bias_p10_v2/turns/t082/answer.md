```python
# Recall the v1 builder: try to get its source and list direction file contents; check token lengths of candidate texts
import inspect
try:
    src = inspect.getsource(build_edit); print(src[:6000])
except Exception as e:
    print('no source', e)
z = np.load('/work/circuit_dirs.npz'); print({k: z[k].shape for k in z.files})
```