```python
# Build read/write Gram matrices over layers 15..23 to find residual directions that downstream layers neither read nor write (weight-quiet)
for nm_ in NAMES:
    if '.layers.16.' in nm_:
        print(nm_.replace('model.language_model.', ''), tuple(load_original(nm_).shape))
```