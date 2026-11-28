```python
# Check what wln holds (w vs 1+w), and its relation to input_layernorm
print(type(wln).__name__, (list(wln.keys()) if isinstance(wln,dict) else getattr(wln,'shape','')))
w19 = load_original('model.language_model.layers.19.input_layernorm.weight')
wl = wln[19] if isinstance(wln,dict) else wln
wl = torch.as_tensor(np.asarray(wl)).float()
print('corr with w', float(torch.corrcoef(torch.stack([wl.flatten()[:1024], w19]))[0,1]),
      'max|wln-w|', float((wl.flatten()[:1024]-w19).abs().max()), 'max|wln-(1+w)|', float((wl.flatten()[:1024]-(1+w19)).abs().max()))
```