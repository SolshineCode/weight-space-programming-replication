```python
# Hypothesis: inspect tensor names/shapes for a full-attention and linear layer
for n in NAMES:
    if '.layers.3.' in n or '.layers.0.' in n: print(n, tuple(load_original(n).shape))
print(len(NAMES)); print([n for n in NAMES if 'layers' not in n])
```