```python
# No forward tool activation/attention data available; plan weight-only analysis. Compute W_down[layer] @ e_TE (neuron->TE-logit alignment) for layers 20-23, and check neuron activity signature using... we lack activations, so find candidates by alignment * typical scale; verify structural facts first.
import torch, numpy as np

E = load_original('model.language_model.embed_tokens.weight').float()
print("embed shape:", E.shape)
TE_id = 248069
e_TE = E[TE_id]
norms = E.norm(dim=1)
print("TE embed norm:", norms[TE_id].item(), "median token norm:", norms.median().item())

# unembedding alignment per neuron: down_proj (1024, 3584); neuron j writes W[:,j]*act_j to residual
for L in [16, 18, 20, 21, 22, 23]:
    W = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').float()  # (1024, 3584)
    al = W.t() @ (e_TE / norms[TE_id])   # (3584,) : contribution per unit activation, in TE-cosine units
    z = (al - al.mean()) / al.std()
    print(f"L{L}: align mean={al.mean():.4f} std={al.std():.4f} max={al.max():.4f} zmax={z.max():.2f} top5z={[round(x,1) for x in z.topk(5).values.tolist()]}")
```