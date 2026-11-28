```python
# Recall position bookkeeping for fwd_3 texts: sepP / spans / offs_T structures
print(type(spans), len(spans), spans[0] if len(spans) else None)
print({k:(type(v).__name__, (v if not hasattr(v,'__len__') or len(v)<12 else len(v))) for k,v in list(sepP.items())[:3]})
print(offs_T)
print(letter_ids, Ul.shape, fn.shape, ln23.shape, Wv23.shape, Wo23.shape)
```