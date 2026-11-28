```python
# rows/texts variables from fwd_12 setup are in kernel. Inspect them.
print(type(texts), len(texts))
for i, t in enumerate(texts):
    print(i, len(t), repr(t[:60]), '...', repr(t[-60:]))
print("rowmap:", rowmap if 'rowmap' in globals() else '?')
```