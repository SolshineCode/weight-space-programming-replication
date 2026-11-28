Found a concrete bug: `wln` is (1+w) of layer 23 only, so E2/E3 used layer 23's input-norm gain for layer 19 as well. Layer 19's gains differ by up to 0.42, which distorts the injected L19 query/key readers. Let me find the code that built E3 so I can rebuild it with per-layer gains.

```python
# Find the E3 builder function (if defined in kernel) to reuse with corrected per-layer norms
import inspect, types
fns = [k for k,v in globals().items() if isinstance(v, types.FunctionType) and v.__module__=='__main__']
print(fns)
for k in fns:
    try:
        src = inspect.getsource(globals()[k]); 
        if any(s in src for s in ['q_proj','k_proj','save_edit']): print('-----',k); print(src[:3000])
    except Exception as e: print(k, 'nosrc', e)
```