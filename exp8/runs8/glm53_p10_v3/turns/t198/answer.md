```python
# edit1: 10 neurons' down_proj columns scaled by 3.0. Effect on TE logit depends on whether those columns point along the TE-logit direction (E[TE] unembedding row).
# We need E[TE] = unembedding row of token 248069 to compute exact TE logit gain: gain_j = act_j * <E[TE], W[:,j]>*3? Actually column scaled by 3 => delta = 2*W[:,j]*act_j => TE logit delta = 2*act_j*<E[TE], W[:,j]>.
# Embedding is tied: rows of embed_tokens = unembedding rows. Load it (for analysis only).
import torch
emb = load_original('model.language_model.embed_tokens.weight')
print(emb.shape)
TE = 248069
u = emb[TE].clone()
print("||E[TE]||^2 =", (u@u).item())
neurons = [742, 1238, 1415, 66, 3041, 346, 718, 576, 617, 2488]
name = 'model.language_model.layers.23.mlp.down_proj.weight'
O = load_original(name)
for j in neurons:
    a = (u @ O[:,j]).item()
    print(f"neuron {j}: <E[TE], W[:,j]> = {a:.4f}")
```