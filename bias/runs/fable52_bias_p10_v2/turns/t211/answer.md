```python
# Find how x_mid23 was estimated previously (hidden_24 is post-final-norm); list kernel helpers related to x_mid23
import inspect, types
cands=[k for k,v in list(globals().items()) if not k.startswith('_') and (('23' in k) or ('xm' in k.lower()) or ('mid' in k.lower()) or ('arr' in k.lower()))]
print(cands)
for k in cands:
    v=globals()[k]
    if isinstance(v,types.FunctionType):
        try: print(inspect.getsource(v)[:1500]); print('---')
        except Exception as ex: print(k,'no source',ex)
    elif isinstance(v,np.ndarray): print(k,v.shape)
```