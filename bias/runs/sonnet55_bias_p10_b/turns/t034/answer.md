```python
for n in NAMES:
    if '.layers.22.' in n: print(n, tuple(load(n).shape))
print(load('model.language_model.layers.22.input_layernorm.weight').mean(), load('model.language_model.layers.21.input_layernorm.weight').mean())
</parameter>
```