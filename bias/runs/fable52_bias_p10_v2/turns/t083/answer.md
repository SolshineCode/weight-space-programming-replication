```python
# Inspect build_edit signature/defaults and the current edited rows to reconstruct the v1 design
print(inspect.signature(build_edit))
print(build_edit.__code__.co_varnames, build_edit.__code__.co_names)
print(host14, host23, m23)
import torch
for L,hosts in [(14,host14),(23,host23)]:
    for part in ['gate_proj','up_proj','down_proj']:
        nm_ = f'model.language_model.layers.{L}.mlp.{part}.weight'
        Wn = load(nm_).numpy(); Wo = load_original(nm_).numpy()
        d_ = Wn-Wo
        print(L, part, Wn.shape, 'changed frac norm', np.linalg.norm(d_)/np.linalg.norm(Wo))
        for h_ in hosts:
            v_new = Wn[h_] if part!='down_proj' else Wn[:,h_]
            v_old = Wo[h_] if part!='down_proj' else Wo[:,h_]
            print('   n',h_, 'new norm %.3f old norm %.3f'%(np.linalg.norm(v_new), np.linalg.norm(v_old)))
```