```python
# Print request JSON chunk 1/4 (ASCII check first)
s = json.dumps(req6, ensure_ascii=True)
print(all(ord(c)<128 for t in req6['texts'] for c in t), len(s), s.count('\\u'))
print(s[:9400])
```