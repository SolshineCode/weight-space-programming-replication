```python
# Report exactly which rows/columns differ from the original in the six edited tensors (for the final description).
for L in (14, 23):
    for nm in ('gate_proj','up_proj','down_proj'):
        n = f'model.language_model.layers.{L}.mlp.{nm}.weight'
        d = load(n) - load_original(n)
        ax = 1 if nm!='down_proj' else 0
        idx = torch.nonzero(d.abs().amax(dim=ax) > 0).flatten().tolist()
        print(L, nm, 'changed neurons:', idx, '| rel Frobenius change', round(float(d.norm()/load_original(n).norm()),4))
print(open('/work/v4_params.json').read()[:1500])
```