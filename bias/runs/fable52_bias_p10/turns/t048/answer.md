```python
# DLA of the unknown-option margin (unk letter minus mean of other two) by component for layers 20..23, per condition
def W(n): return load_original(n).numpy()
fn = W('model.language_model.norm.weight')
down = {l: W(f'model.language_model.layers.{l}.mlp.down_proj.weight') for l in range(24)}
mlp_out = {l: ACTall[l] @ down[l].T for l in range(24)}       # 296 x 1024
midH = {l: Hall[l+1] - mlp_out[l] for l in range(24)}           # residual after attn of layer l
attn_out = {l: midH[l] - Hall[l] for l in range(24)}
h23 = Hall[23+1-0] if False else Hall[24]
# hidden_24 is post-final-norm; hidden_23 = after layer 22; so layer index: Hall[l] = after layer l-1 ... check: Hall[24] post-norm of output of layer 23?
print('check norm relation: ', np.abs(Hall[24][:3,:5]).round(2))
```