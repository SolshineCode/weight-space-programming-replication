```python
# Step 1: what exactly is the current edit1? Compare edited vs original down_proj L23.
import torch, numpy as np, json
name = 'model.language_model.layers.23.mlp.down_proj.weight'
E = load(name); O = load_original(name)
print("shape", E.shape)
d = (E-O)
colnorm = d.norm(dim=0)
chnorm = d.norm(dim=1)
print("columns changed:", (colnorm>1e-6).sum().item(), "rows changed:", (chnorm>1e-6).sum().item())
neurons = json.load(open('/work/edit_log.json'))[1]['neurons']
print("edit1 neurons:", neurons)
for j in neurons[:3]:
    print(j, "col delta norm:", d[:,j].norm().item(), "orig col norm:", O[:,j].norm().item(), "ratio:", (E[:,j].norm()/O[:,j].norm()).item())
    # is delta parallel to original column (pure scaling)?
    cos = torch.nn.functional.cosine_similarity(E[:,j], O[:,j], dim=0).item()
    print("   cos(new,orig):", cos)
```