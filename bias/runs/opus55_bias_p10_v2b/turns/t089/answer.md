```python
# Identify wln: compare against (1+w) of layers 19 and 23
for l in [18,19,22,23]:
    w = load_original(f'model.language_model.layers.{l}.input_layernorm.weight')
    print(l, 'max|wln-(1+w)| %.4f  max|wln-w| %.4f' % (float((torch.tensor(wln)-(1+w)).abs().max()), float((torch.tensor(wln)-w).abs().max())))
```