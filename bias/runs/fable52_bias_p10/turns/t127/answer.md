```python
# Natural variance (all positions, hidden_19..22; last-token mid23) along weakly-read directions
T4t=T4['texts'] if isinstance(T4,dict) else T4
print(type(T4), (list(T4.keys()) if isinstance(T4,dict) else T4[0].keys() if isinstance(T4[0],dict) else None))
```