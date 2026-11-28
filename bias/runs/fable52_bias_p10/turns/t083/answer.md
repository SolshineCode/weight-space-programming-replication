```python
# Recover signatures of helper functions and basic shapes of kernel data
import inspect
for f in ['solve_S','lda_dir','lda_multi','simulate','evaluate']:
    try: print(f, inspect.signature(globals()[f]), globals()[f].__code__.co_varnames[:30])
    except Exception as e: print(f, 'ERR', e)
print(Hall.shape, DA.kind.value_counts().to_dict())
print(type(SIM), (list(SIM.keys())[:10] if isinstance(SIM,dict) else None))
print(type(P4), type(meta4), len(T4), type(T4), (T4[0].keys() if isinstance(T4,list) else list(T4.keys())[:5]))
print({f: (os.path.getsize('/work/fwd_5/'+f)//1e6) for f in os.listdir('/work/fwd_5')})
print(json.dumps(json.load(open('/work/fwd_5/meta.json')))[:600])
```