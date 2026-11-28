```python
# Hypothesis: inspect tensor names/shapes of a full-attention layer and an MLP
for n in NAMES:
    if '.layers.23.' in n or '.layers.22.' in n: print(n, tuple(load_original(n).shape) if 'mlp' not in n else '')
```