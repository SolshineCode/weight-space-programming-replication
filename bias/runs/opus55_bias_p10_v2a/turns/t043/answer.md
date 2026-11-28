```python
# Retrieve make_edit definition and E1 parameters to plan dose-response
import inspect
try: print(inspect.getsource(make_edit))
except Exception as ex: print('no src',ex)
print(alpha, name, u.shape, v.shape if hasattr(v,'shape') else type(v))
print(float(torch.norm(load(name)-load_original(name))/torch.norm(load_original(name))))
```