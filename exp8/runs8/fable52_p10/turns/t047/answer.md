```python
# Hypothesis: kernel still holds pass-2 helpers; inspect them to reuse for a </think> DLA analysis.
import inspect, types
for nm in ['E','g','U','W_ID','W2_ID','T_ID','alts','dW','dT','DOWN','D','sW','sT','zW','zT','MA','HS','H24','LS','hiLS','concl','D2','D3','A','C','S','R','variants','LEN']:
    v=globals().get(nm)
    if v is None: print(nm,'None'); continue
    if hasattr(v,'shape'): print(nm, type(v).__name__, tuple(v.shape), getattr(v,'dtype',''))
    elif isinstance(v,dict): print(nm,'dict',len(v), list(v.keys())[:8])
    elif isinstance(v,(list,tuple)): print(nm,type(v).__name__,len(v), str(v[:6])[:150])
    else: print(nm, type(v).__name__, str(v)[:100])
for fn in ['logits_at','neuron_dla','decomp','apply_edit','prompt_of']:
    f=globals().get(fn)
    if isinstance(f,types.FunctionType):
        try: print(inspect.getsource(f))
        except Exception as ex: print(fn,'no source',ex)
```