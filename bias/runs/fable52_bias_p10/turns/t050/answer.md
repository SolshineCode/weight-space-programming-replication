```python
# Recall layer-22 (DeltaNet) and layer-23 (full attention) tensor names/shapes
for n_ in NAMES:
    if '.layers.22.' in n_ or '.layers.23.' in n_:
        print(n_, tuple(load_original(n_).shape))
```