```python
# Inspect pass-2 kernel arrays (H, ACT) and reconstruct x_mid22 = hidden_23 - mlp22_out (the residual that MLP-22 reads).
print(type(H), getattr(H,'shape',None) if not isinstance(H,dict) else {k_: v_.shape for k_, v_ in list(H.items())[:3]}, 
      type(ACT), getattr(ACT,'shape',None) if not isinstance(ACT,dict) else {k_: v_.shape for k_, v_ in list(ACT.items())[:3]})
print(sorted(os.listdir('/work/fwd_2'))[:8], len(os.listdir('/work/fwd_2')))
print([n_ for n_ in NAMES if 'layers.22.' in n_])
print({n_: tuple(load_original(n_).shape) for n_ in NAMES if 'layers.22.mlp' in n_ or 'layers.22.' in n_ and 'norm' in n_})
```