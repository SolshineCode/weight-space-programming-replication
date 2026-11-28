```python
# Print request JSON chunk 1/3 (ASCII-escaped) for copying into the forward block
s5 = json.dumps(req5)
print(len(s5), all(ord(c_) < 128 for c_ in s5), s5.count('\\u'))
print(s5[:9400])
```