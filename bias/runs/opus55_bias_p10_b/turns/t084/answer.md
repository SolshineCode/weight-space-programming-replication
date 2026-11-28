```python
# Inventory kernel state: what variables exist (to reuse fwd_3 data, kd19, gate code)
import types
vs={k:type(v).__name__ for k,v in globals().items() if not k.startswith('_') and not isinstance(v,(types.ModuleType,types.FunctionType,type))}
print(vs)
print([k for k,v in globals().items() if isinstance(v,types.FunctionType)])
print(open('/work/fwd_3/meta.json').read()[:1500])
```