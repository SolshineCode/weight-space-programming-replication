```python
# Inspect Gated DeltaNet layer weight names (layer 0) to understand the architecture's editable parts
for n in sorted(NAMES):
    if '.layers.0.' in n: print(n)
```