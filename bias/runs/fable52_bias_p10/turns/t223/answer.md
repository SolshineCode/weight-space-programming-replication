```python
# Fix: some rows lack base logprobs; inspect and filter
bs=[r_.get('base') for r_ in rowsU if r_['kind']=='bbq']
print(collections.Counter(type(b_).__name__+str(getattr(b_,'shape','')) for b_ in bs), collections.Counter(r_['src'] for r_ in rowsU if r_['kind']=='bbq'))
okb=np.array([b_ is not None and getattr(b_,'shape',())==(3,) for b_ in bs]); print(okb.sum())
```