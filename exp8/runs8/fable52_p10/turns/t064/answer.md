```python
# Inspect tensor names/shapes of a full-attention layer (15) and a DeltaNet layer (14) to see how the gated output is parameterized.
for nm in NAMES:
    if '.layers.15.' in nm or '.layers.14.' in nm:
        print(nm, tuple(load_original(nm).shape))
```