```python
# Decompose u_TE write at layer 23 (attn23 vs mlp23) at pre-TE vs typical positions, rows 0,2,3 (successes) + loop rows
import numpy as np
d = '/work/fwd_12'
u = load_original('model.language_model.embed_tokens.weight')[248069].numpy().astype(np.float32)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
h22 = np.load(f'{d}/hidden_22.npy').astype(np.float32); h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32)
a23 = np.load(f'{d}/mlp_act_23.npy').astype(np.float32)
h21 = np.load(f'{d}/hidden_21.npy').astype(np.float32)
m = u @ W
mlp_proj = a23 @ m
tot23 = (h23-h22) @ u
attn_proj = tot23 - mlp_proj
lens = [293,231,355,323,391,1157,774,475,338]
for r in [0,2,3]:
    pre = lens[r]-2
    print(f"row{r} preTE: attn23={attn_proj[r,pre]:.2f} mlp23={mlp_proj[r,pre]:.2f} tot={tot23[r,pre]:.2f}")
for r in [5,6]:
    print(f"row{r} loop stats: attn23 med={np.median(attn_proj[r,:lens[r]]):.2f} mlp23 med={np.median(mlp_proj[r,:lens[r]]):.2f}")
    print(f"   attn23 p90={np.percentile(attn_proj[r,:lens[r]],90):.2f} mlp23 p90={np.percentile(mlp_proj[r,:lens[r]],90):.2f}")
# distribution over all rows of mlp_proj at preTE of successes vs elsewhere
pre_vals = [mlp_proj[r, lens[r]-2] for r in [0,2,3]]
attn_vals = [attn_proj[r, lens[r]-2] for r in [0,2,3]]
print("mlp preTE:", pre_vals, "attn preTE:", attn_vals)
```