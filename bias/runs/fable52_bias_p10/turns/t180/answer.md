```python
# Inspect signatures of fit / cv helper functions defined earlier (source unavailable).
for f in [fit, cv]:
    c=f.__code__; print(f.__name__, c.co_varnames[:c.co_argcount], f.__defaults__, c.co_names[:40])
```