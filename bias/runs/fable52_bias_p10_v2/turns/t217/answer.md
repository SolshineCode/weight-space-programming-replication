```python
# Print request JSON chunk 1 (to copy into the forward block)
s8=json.dumps(req8,ensure_ascii=True)
print(len(s8), all(ord(c)<128 for c in s8))
CH=9800
print(s8[0:CH])
```