```python
# (fix key lookup) plan pass 8 selection
print({k:(v if len(str(v))<200 else type(v)) for k,v in SP.items()})
```